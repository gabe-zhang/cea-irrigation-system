// DFRobot SEN0754 bench test. USB telemetry uses the controller's 9600 baud.
// Sensor UART uses the factory address (1), 115200 baud, and mm units.
// Uno wiring: red to 5V, black to GND, green (TX) to D2, blue (RX) to D3.
// D2 and D3 are relay pins in the controller firmware.
#include <SoftwareSerial.h>
SoftwareSerial sensorSerial(2, 3);

// Measure from the sensor face to the tank's zero-level reference.
constexpr float INSTALLATION_HEIGHT_CM = 200.0;
constexpr unsigned long SAMPLE_INTERVAL_MS = 1000;
constexpr unsigned long RESPONSE_TIMEOUT_MS = 100;

// Read two registers starting at 0x0101: real-time distance and temperature.
constexpr uint8_t READ_REQUEST[] = {
  0x01, 0x03, 0x01, 0x01, 0x00, 0x02, 0x94, 0x37
};
constexpr uint8_t RESPONSE_HEADER[] = {0x01, 0x03, 0x04};
constexpr uint8_t RESPONSE_SIZE = 9;  // Header, two registers, and CRC.

unsigned long lastRequestMs;
bool awaitingResponse = false;
bool sawCrcError = false;
uint8_t response[RESPONSE_SIZE];
uint8_t responseLength = 0;

uint16_t modbusCrc(const uint8_t* bytes, uint8_t length) {
  uint16_t crc = 0xFFFF;
  for (uint8_t i = 0; i < length; ++i) {
    crc ^= bytes[i];
    for (uint8_t bit = 0; bit < 8; ++bit) {
      const bool lowBitSet = crc & 1;
      crc >>= 1;
      if (lowBitSet) crc ^= 0xA001;
    }
  }
  return crc;
}

uint16_t readRegister(const uint8_t* bytes) {
  return (static_cast<uint16_t>(bytes[0]) << 8) | bytes[1];
}

// Use alternating tag/value fields, with literal null for unavailable values.
void printSample(const __FlashStringHelper* status, bool validDistance,
                 float distanceCm, bool validTemperature,
                 int16_t temperatureTenthsC) {
  Serial.print(F("water_level_cm,"));
  if (validDistance && distanceCm <= INSTALLATION_HEIGHT_CM) {
    Serial.print(INSTALLATION_HEIGHT_CM - distanceCm, 1);
  } else {
    Serial.print(F("null"));
  }

  Serial.print(F(",water_distance_cm,"));
  if (validDistance) Serial.print(distanceCm, 1);
  else Serial.print(F("null"));

  Serial.print(F(",water_sensor_temp_c,"));
  if (validTemperature) Serial.print(temperatureTenthsC / 10.0, 1);
  else Serial.print(F("null"));

  Serial.print(F(",water_status,"));
  Serial.println(status);
}

void reportResponse() {
  const uint16_t distanceMm = readRegister(&response[3]);
  const float distanceCm = distanceMm / 10.0;
  const int16_t temperatureTenthsC =
      static_cast<int16_t>(readRegister(&response[5]));

  if (distanceMm == 0xFFFD) {
    printSample(F("no_echo"), false, 0, true, temperatureTenthsC);
  } else if (distanceMm == 0xFFFE) {
    printSample(F("interference"), false, 0, true, temperatureTenthsC);
  } else if (distanceCm > INSTALLATION_HEIGHT_CM) {
    printSample(F("out_of_range"), true, distanceCm, true, temperatureTenthsC);
  } else {
    printSample(F("ok"), true, distanceCm, true, temperatureTenthsC);
  }
}

bool receiveResponse() {
  // Bound work per call, even if the UART receives continuous noise.
  for (int remaining = sensorSerial.available(); remaining > 0; --remaining) {
    response[responseLength++] = sensorSerial.read();
    if (responseLength < RESPONSE_SIZE) continue;

    if (memcmp(response, RESPONSE_HEADER, sizeof(RESPONSE_HEADER)) == 0) {
      const uint16_t wireCrc =
          response[7] | (static_cast<uint16_t>(response[8]) << 8);
      if (modbusCrc(response, RESPONSE_SIZE - 2) == wireCrc) return true;
      sawCrcError = true;
    }

    // Keep overlapping candidates so leading noise cannot hide a reply.
    memmove(response, response + 1, --responseLength);
  }
  return false;
}

void pollWaterLevel(unsigned long now) {
  if (awaitingResponse) {
    if (receiveResponse()) {
      awaitingResponse = false;
      reportResponse();
    } else if (now - lastRequestMs >= RESPONSE_TIMEOUT_MS) {
      awaitingResponse = false;
      printSample(sawCrcError ? F("crc_error") : F("timeout"),
                  false, 0, false, 0);
    }
    return;
  }

  if (now - lastRequestMs < SAMPLE_INTERVAL_MS) return;

  // Discard bytes buffered before this request.
  for (int remaining = sensorSerial.available(); remaining > 0; --remaining) {
    sensorSerial.read();
  }
  responseLength = 0;
  sawCrcError = false;
  lastRequestMs = now;
  sensorSerial.write(READ_REQUEST, sizeof(READ_REQUEST));
  awaitingResponse = true;
}

void setup() {
  Serial.begin(9600);
  sensorSerial.begin(115200);
  lastRequestMs = millis() - SAMPLE_INTERVAL_MS;
}

void loop() {
  pollWaterLevel(millis());
}
