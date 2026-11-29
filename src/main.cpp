/*
 * SMART ALARM CLOCK - ESP32-CAM + TinyML + OLED + MAX30102
 * Board: AI-Thinker ESP32-CAM (OV3660)
 *
 * Person-detection code is adapted from the working original in:
 * https://github.com/varshinid-prog/iot/blob/main/src/main.cpp
 *
 * Workflow:
 * 1. Momentarily connect START_TRIGGER_PIN (GPIO13) to GND.
 * 2. Buzzer rings while the camera runs the original person/not-person model.
 * 3. Three consecutive person-positive frames stop the alarm.
 * 4. MAX30102 takes one heart-rate measurement after person detection.
 * 5. MPU6050 monitors real accelerometer and gyroscope movement.
 * 6. OLED displays heart-rate, live movement status and routine completion.
 *
 * Important limitations:
 * - The model detects person presence, NOT standing posture.
 * - MPU6050 movement thresholds are configurable and may need calibration for mounting and user movement.
 * - MAX30102 heart-rate values are demonstration estimates, not medical readings.
 * - No RTC is installed: the jumper is a manual alarm-start trigger for the demo.
 */

#include <Arduino.h>
#include <math.h>
#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include "MAX30105.h"
#include "heartRate.h"

#include "esp_heap_caps.h"
#include "esp_camera.h"

#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "person_detect_model_data.h"

// ------------------------- PIN CONFIGURATION -------------------------
// AI-Thinker ESP32-CAM camera pinout (keep unchanged)
#define CAM_PIN_PWDN     32
#define CAM_PIN_RESET    -1
#define CAM_PIN_XCLK      0
#define CAM_PIN_SIOD     26
#define CAM_PIN_SIOC     27
#define CAM_PIN_Y9       35
#define CAM_PIN_Y8       34
#define CAM_PIN_Y7       39
#define CAM_PIN_Y6       36
#define CAM_PIN_Y5       21
#define CAM_PIN_Y4       19
#define CAM_PIN_Y3       18
#define CAM_PIN_Y2        5
#define CAM_PIN_VSYNC    25
#define CAM_PIN_HREF     23
#define CAM_PIN_PCLK     22

// OLED + MAX30102 share the same I2C bus.
static constexpr int I2C_SDA_PIN = 14;
static constexpr int I2C_SCL_PIN = 15;
static constexpr uint8_t OLED_ADDRESS = 0x3C;

// GPIO13 is the manual start trigger: briefly connect it to GND.
static constexpr int START_TRIGGER_PIN = 13;

// Buzzer mode: true = PUBLIC mode (silent), false = normal alarm sound.
#define PUBLIC_MODE true

// GPIO2 controls the active-HIGH buzzer output.
static constexpr int BUZZER_PIN = 2;

static void setBuzzer(bool on) {
    if (PUBLIC_MODE) {
        digitalWrite(BUZZER_PIN, LOW);
    } else {
        digitalWrite(BUZZER_PIN, on ? HIGH : LOW);
    }
}
static constexpr int kFlashLedPin = 4; // Original onboard flash LED indicator

// ------------------------- MODEL CONFIGURATION -------------------------
static constexpr int kInputWidth = 96;
static constexpr int kInputHeight = 96;
static constexpr size_t kTensorArenaBytes = 240 * 1024;
static uint8_t *tensorArena = nullptr;

static const float kPersonThreshold = 0.65f;
static constexpr int kFramesToConfirm = 3;

static const tflite::Model *model = nullptr;
static tflite::MicroInterpreter *interpreter = nullptr;
static TfLiteTensor *inputTensor = nullptr;
static TfLiteTensor *outputTensor = nullptr;

static int consecutivePersonFrames = 0;
static uint32_t inferenceCount = 0;
static float latestPersonScore = 0.0f;

// ------------------------- SENSOR / DISPLAY -------------------------
static Adafruit_SSD1306 display(128, 64, &Wire, -1);
static MAX30105 particleSensor;
static bool oledReady = false;
static bool maxReady = false;
static bool mpuReady = false;

static constexpr long kFingerIrThreshold = 50000; // Based on this module's observed readings
static constexpr int kRequiredHeartbeats = 3;
static constexpr int kMinimumValidBpmSamples = kRequiredHeartbeats - 1;
static constexpr uint32_t kFingerWaitTimeoutMs = 15000;
static constexpr uint32_t kPulseMeasurementTimeoutMs = 20000;
static constexpr uint32_t kFingerLossTimeoutMs = 5000;
// Five deliberate handheld movement strokes, intended to represent roughly
// a 1.5 ft (0.457 m) hand movement per step. IMUs cannot measure that distance
// reliably by double integration, so count one complete motion burst + settle.
static constexpr uint32_t kMpuSampleIntervalMs = 20;       // 50 Hz
static constexpr uint8_t kRequiredSteps = 5;
static constexpr uint32_t kStepMinIntervalMs = 350;
static constexpr uint32_t kStepMaxIntervalMs = 2000;
static constexpr uint32_t kStepGapTimeoutMs = 2300;
static constexpr uint32_t kStepMinMotionMs = 100;
static constexpr uint32_t kStepSettleMs = 140;
static constexpr float kStepStartThreshold = 1.25f;
static constexpr float kStepEndThreshold = 0.55f;
static constexpr float kStepPeakThreshold = 1.55f;
static constexpr float kGyroContribution = 0.10f;
static constexpr float kGravityFilterAlpha = 0.015f;
static constexpr float kActivityFilterAlpha = 0.22f;
static constexpr uint32_t kDoneScreenMs = 12000;

static bool pulseWindowActive = false;
static uint32_t pulseWindowStartMs = 0;
static uint32_t pulseStateStartMs = 0;
static uint32_t lastFingerSeenMs = 0;
static int detectedHeartbeatCount = 0;
static bool pulseTimedOut = false;
static uint32_t lastBeatMs = 0;
static long currentIrValue = 0;
static float latestBpm = 0.0f;
static float bpmSum = 0.0f;
static int validBpmSamples = 0;
static float acceptedHeartRateBpm = 0.0f;

// MPU step tracking.
static uint32_t lastMpuSampleMs = 0;
static uint32_t lastActivityDisplayMs = 0;
static uint32_t lastStepPeakMs = 0;
static uint32_t previousStepIntervalMs = 0;
static uint32_t motionBurstStartMs = 0;
static uint32_t belowEndThresholdSinceMs = 0;
static uint8_t completedSteps = 0;
static float gravityMagnitudeEstimate = 9.80665f;
static float filteredActivitySignal = 0.0f;
static float latestDynamicAcceleration = 0.0f;
static float latestGyroMagnitude = 0.0f;
static float motionBurstPeak = 0.0f;
static bool motionBurstActive = false;
static bool gravityEstimateReady = false;

// ------------------------- STATE MACHINE -------------------------
enum SystemState {
    WAITING_FOR_TRIGGER,
    ALARM_RINGING,
    MEASURE_HEART_RATE,
    DETECT_ACTIVITY,
    ROUTINE_COMPLETE
};

static SystemState systemState = WAITING_FOR_TRIGGER;
static uint32_t stateStartMs = 0;
static uint32_t lastDisplayUpdateMs = 0;
static uint32_t lastBuzzerToggleMs = 0;
static bool buzzerIsOn = false;
static bool triggerLatched = false;

// ------------------------- OLED HELPERS -------------------------
static void showScreen(const char *line1,
                       const char *line2 = "",
                       const char *line3 = "",
                       const char *line4 = "") {
    if (!oledReady) return;

    display.clearDisplay();
    display.setTextSize(1);
    display.setTextColor(SSD1306_WHITE);
    display.setTextWrap(false);
    display.setCursor(0, 0);
    display.println(line1);
    display.println(line2);
    display.println(line3);
    display.println(line4);
    display.display();
}

static void showAlarmScreen() {
    if (!oledReady) return;

    display.clearDisplay();
    display.setTextSize(1);
    display.setTextColor(SSD1306_WHITE);
    display.setTextWrap(false);
    display.setCursor(0, 0);
    display.println("ALARM ACTIVE");
    display.println(PUBLIC_MODE ? "Buzzer: SILENT MODE" : "Buzzer: RINGING");
    display.printf("Person: %d%%\n", (int)(latestPersonScore * 100.0f));
    display.printf("Frames: %d/%d\n", consecutivePersonFrames, kFramesToConfirm);
    display.println(consecutivePersonFrames > 0 ? "Person candidate..." : "Scanning for person");
    display.printf("Frames scanned: %lu", (unsigned long)inferenceCount);
    display.display();
}

static void showPulseScreen(const char *heading) {
    if (!oledReady) return;
    const bool fingerDetected = pulseWindowActive || currentIrValue >= kFingerIrThreshold;
    const int progress = detectedHeartbeatCount > kRequiredHeartbeats ? kRequiredHeartbeats : detectedHeartbeatCount;
    display.clearDisplay();
    display.setTextSize(1);
    display.setTextColor(SSD1306_WHITE);
    display.setTextWrap(false);
    display.setCursor(0, 0);
    display.println(fingerDetected ? "FINGER DETECTED" : "WAITING FOR FINGER");
    if (latestBpm > 0.0f) display.printf("Latest: %.0f BPM\n", latestBpm);
    else display.println("Latest: -- BPM");
    display.printf("Valid beats: %d/%d\n", progress, kRequiredHeartbeats);
    display.printf("IR: %ld\n", currentIrValue);
    const int barWidth = 120 * progress / kRequiredHeartbeats;
    display.drawRect(3, 54, 122, 8, SSD1306_WHITE);
    if (barWidth > 0) display.fillRect(4, 55, barWidth, 6, SSD1306_WHITE);
    display.display();
}

static void showActivityScreen() {
    if (!oledReady) return;
    display.clearDisplay();
    display.setTextSize(1);
    display.setTextColor(SSD1306_WHITE);
    display.setTextWrap(false);
    display.setCursor(0, 0);
    display.println("WAKE-UP ACTIVITY");
    display.printf("Progress: %u/%u movements\n", completedSteps, kRequiredSteps);
    display.printf("Accel: %.1f m/s2\n", latestDynamicAcceleration);
    display.printf("Gyro: %.1f rad/s\n", latestGyroMagnitude);
    display.println(motionBurstActive ? "Movement detected!" : "Move device, then pause");
    display.println(completedSteps >= kRequiredSteps ? "ACTIVITY VERIFIED" : "Keep going...");
    display.display();
}

static void enterState(SystemState nextState) {
    systemState = nextState;
    stateStartMs = millis();
    lastDisplayUpdateMs = 0;

    switch (systemState) {
        case WAITING_FOR_TRIGGER:
            Serial.println("[STATE] WAITING_FOR_TRIGGER");
            showScreen("SMART ALARM CLOCK", "Ready for demo", "Short GPIO13 to GND", "to start alarm");
            break;

        case ALARM_RINGING:
            Serial.println("[STATE] ALARM_RINGING - show yourself to camera");
            consecutivePersonFrames = 0;
            buzzerIsOn = false;
            lastBuzzerToggleMs = 0;
            latestPersonScore = 0.0f;
            showAlarmScreen();
            break;

        case MEASURE_HEART_RATE:
            if (pollPulseSensor()) {
                acceptedHeartRateBpm = bpmSum / static_cast<float>(validBpmSamples);
                Serial.printf("[PULSE] Accepted heart rate: %.1f BPM\n", acceptedHeartRateBpm);
                char acceptedLine[22];
                snprintf(acceptedLine, sizeof(acceptedLine), "HR ACCEPTED: %.0f BPM", acceptedHeartRateBpm);
                showScreen("HEART RATE COMPLETE", acceptedLine, "3 heartbeats collected", "Starting activity...");
                delay(1200);
                enterState(DETECT_ACTIVITY);
            } else if (pulseTimedOut) {
                showScreen("HEART RATE TIMEOUT",
                           pulseWindowActive ? "Not enough valid beats" : "No finger detected",
                           "Check finger placement", "Returning to ready...");
                delay(2000);
                enterState(WAITING_FOR_TRIGGER);
            } else {
                updatePulseUi();
            }
            break;

        case DETECT_ACTIVITY:
            Serial.println("[STATE] DETECT_ACTIVITY - complete 5 walking-like steps");
            lastMpuSampleMs = 0;
            lastActivityDisplayMs = 0;
            lastStepPeakMs = 0;
            previousStepIntervalMs = 0;
            motionBurstStartMs = 0;
            belowEndThresholdSinceMs = 0;
            completedSteps = 0;
            gravityMagnitudeEstimate = 9.80665f;
            filteredActivitySignal = 0.0f;
            latestDynamicAcceleration = 0.0f;
            latestGyroMagnitude = 0.0f;
            motionBurstPeak = 0.0f;
            motionBurstActive = false;
            gravityEstimateReady = false;
            showScreen("STEP VERIFICATION", "Move device ~1.5 ft", "Pause briefly", "Repeat 5 times");
            break;

        case ROUTINE_COMPLETE: {
            char line2[22];
            char line3[22];
            snprintf(line2, sizeof(line2), "Heart rate: %.0f BPM", acceptedHeartRateBpm);
            snprintf(line3, sizeof(line3), "Movement confirmed");
            Serial.printf("[DONE] accepted heart rate=%.1f BPM\n", acceptedHeartRateBpm);
            showScreen("WAKE ROUTINE DONE", line2, line3, "Have a good day!");
            break;
        }
    }
}

// ------------------------- ORIGINAL CAMERA INITIALIZATION -------------------------
static bool initCamera() {
    camera_config_t config = {};
    config.ledc_channel = LEDC_CHANNEL_0;
    config.ledc_timer = LEDC_TIMER_0;
    config.pin_d0 = CAM_PIN_Y2;
    config.pin_d1 = CAM_PIN_Y3;
    config.pin_d2 = CAM_PIN_Y4;
    config.pin_d3 = CAM_PIN_Y5;
    config.pin_d4 = CAM_PIN_Y6;
    config.pin_d5 = CAM_PIN_Y7;
    config.pin_d6 = CAM_PIN_Y8;
    config.pin_d7 = CAM_PIN_Y9;
    config.pin_xclk = CAM_PIN_XCLK;
    config.pin_pclk = CAM_PIN_PCLK;
    config.pin_vsync = CAM_PIN_VSYNC;
    config.pin_href = CAM_PIN_HREF;
    config.pin_sccb_sda = CAM_PIN_SIOD;
    config.pin_sccb_scl = CAM_PIN_SIOC;
    config.pin_pwdn = CAM_PIN_PWDN;
    config.pin_reset = CAM_PIN_RESET;
    config.xclk_freq_hz = 20000000;
    config.pixel_format = PIXFORMAT_GRAYSCALE;
    config.frame_size = FRAMESIZE_QQVGA; // 160x120
    config.jpeg_quality = 12;
    config.fb_count = 1;

    if (psramFound()) {
        config.fb_location = CAMERA_FB_IN_PSRAM;
        config.grab_mode = CAMERA_GRAB_WHEN_EMPTY;
    } else {
        config.fb_location = CAMERA_FB_IN_DRAM;
        config.grab_mode = CAMERA_GRAB_WHEN_EMPTY;
    }

    esp_err_t err = esp_camera_init(&config);
    if (err != ESP_OK) {
        Serial.printf("[CAM] init failed: 0x%x\n", err);
        return false;
    }

    sensor_t *sensor = esp_camera_sensor_get();
    if (sensor) {
        Serial.printf("[CAM] sensor PID: 0x%04x\n", sensor->id.PID);
    }
    return true;
}

/*
 * Original model preprocessing: crop the central 120x120 square from the
 * 160x120 grayscale camera frame and resize to 96x96. Preserve the original
 * int8 conversion used by the working repository version.
 */
static bool preprocessFrame(const camera_fb_t *fb) {
    if (!fb || !fb->buf || fb->format != PIXFORMAT_GRAYSCALE) return false;
    if (!inputTensor || !inputTensor->data.raw) return false;
    if (fb->width < fb->height || fb->height < kInputHeight) return false;

    const int cropSize = fb->height;
    const int cropX = (fb->width - cropSize) / 2;

    for (int y = 0; y < kInputHeight; ++y) {
        const int sourceY = (y * cropSize) / kInputHeight;
        for (int x = 0; x < kInputWidth; ++x) {
            const int sourceX = cropX + (x * cropSize) / kInputWidth;
            const uint8_t pixel = fb->buf[sourceY * fb->width + sourceX];
            const int index = y * kInputWidth + x;

            if (inputTensor->type == kTfLiteInt8) {
                inputTensor->data.int8[index] = static_cast<int8_t>(pixel ^ 0x80);
            } else if (inputTensor->type == kTfLiteUInt8) {
                inputTensor->data.uint8[index] = pixel;
            } else {
                Serial.printf("[ML] unsupported input tensor type: %d\n", inputTensor->type);
                return false;
            }
        }
    }
    return true;
}

static bool initModel() {
    model = tflite::GetModel(g_person_detect_model_data);
    if (!model) {
        Serial.println("[ML] model pointer is null");
        return false;
    }

    if (model->version() != TFLITE_SCHEMA_VERSION) {
        Serial.printf("[ML] schema mismatch: model=%d runtime=%d\n",
                      model->version(), TFLITE_SCHEMA_VERSION);
        return false;
    }

    static tflite::AllOpsResolver resolver;

    tensorArena = static_cast<uint8_t *>(
        heap_caps_malloc(kTensorArenaBytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
    if (!tensorArena) {
        tensorArena = static_cast<uint8_t *>(
            heap_caps_malloc(kTensorArenaBytes, MALLOC_CAP_8BIT));
    }
    if (!tensorArena) {
        Serial.println("[ML] tensor arena allocation failed");
        return false;
    }

    static tflite::MicroInterpreter staticInterpreter(
        model, resolver, tensorArena, kTensorArenaBytes);
    interpreter = &staticInterpreter;

    TfLiteStatus allocStatus = interpreter->AllocateTensors();
    if (allocStatus != kTfLiteOk) {
        Serial.println("[ML] AllocateTensors failed");
        return false;
    }

    inputTensor = interpreter->input(0);
    outputTensor = interpreter->output(0);
    if (!inputTensor || !outputTensor) {
        Serial.println("[ML] input/output tensor missing");
        return false;
    }

    Serial.printf("[ML] input: %d x %d x %d, type=%d, scale=%f, zero=%d\n",
                  inputTensor->dims->data[1], inputTensor->dims->data[2],
                  inputTensor->dims->data[3], inputTensor->type,
                  inputTensor->params.scale, inputTensor->params.zero_point);
    Serial.printf("[ML] output type=%d elements=%d\n",
                  outputTensor->type, outputTensor->dims->data[1]);

    if (inputTensor->dims->data[1] != kInputHeight ||
        inputTensor->dims->data[2] != kInputWidth ||
        inputTensor->dims->data[3] != 1) {
        Serial.println("[ML] unexpected model input dimensions");
        return false;
    }
    return true;
}

static float outputScore(int index) {
    if (!outputTensor || index >= outputTensor->dims->data[1]) return 0.0f;

    if (outputTensor->type == kTfLiteInt8) {
        return (static_cast<int32_t>(outputTensor->data.int8[index]) -
                outputTensor->params.zero_point) * outputTensor->params.scale;
    }
    if (outputTensor->type == kTfLiteUInt8) {
        return (static_cast<int32_t>(outputTensor->data.uint8[index]) -
                outputTensor->params.zero_point) * outputTensor->params.scale;
    }
    if (outputTensor->type == kTfLiteFloat32) {
        return outputTensor->data.f[index];
    }
    return 0.0f;
}

// Returns true when an inference completed; writes confirmed person state.
static bool runPersonDetection(bool &confirmedPerson) {
    confirmedPerson = false;
    const uint32_t startMs = millis();

    camera_fb_t *fb = esp_camera_fb_get();
    if (!fb) {
        Serial.println("[CAM] frame capture failed");
        return false;
    }

    const bool preprocessed = preprocessFrame(fb);
    esp_camera_fb_return(fb);
    if (!preprocessed) {
        Serial.println("[ML] preprocessing failed");
        return false;
    }

    const uint32_t invokeStart = millis();
    if (interpreter->Invoke() != kTfLiteOk) {
        Serial.println("[ML] Invoke failed");
        digitalWrite(kFlashLedPin, LOW);
        return false;
    }

    // Official person-detection model output order: 1 = person, 0 = not-person.
    const float personScore = outputScore(1);
    const float noPersonScore = outputScore(0);
    latestPersonScore = personScore;
    const bool personThisFrame = personScore >= kPersonThreshold &&
                                 personScore > noPersonScore;

    consecutivePersonFrames = personThisFrame ? consecutivePersonFrames + 1 : 0;
    confirmedPerson = consecutivePersonFrames >= kFramesToConfirm;
    digitalWrite(kFlashLedPin, confirmedPerson ? HIGH : LOW);

    ++inferenceCount;
    Serial.printf("[%lu] person=%.3f no_person=%.3f result=%s inference=%lu ms total=%lu ms\n",
                  static_cast<unsigned long>(inferenceCount), personScore, noPersonScore,
                  confirmedPerson ? "PERSON" : (personThisFrame ? "PERSON_PENDING" : "NO_PERSON"),
                  static_cast<unsigned long>(millis() - invokeStart),
                  static_cast<unsigned long>(millis() - startMs));
    showAlarmScreen();
    return true;
}

// ------------------------- MAX30102 HEART-RATE DEMO -------------------------
static void drainPulseFifo() {
    particleSensor.check();
    while (particleSensor.available()) {
        particleSensor.nextSample();
    }
}

static void resetPulseWindow() {
    pulseWindowActive = false;
    pulseWindowStartMs = 0;
    lastFingerSeenMs = 0;
    lastBeatMs = 0;
    latestBpm = 0.0f;
    bpmSum = 0.0f;
    validBpmSamples = 0;
    detectedHeartbeatCount = 0;
}

static void startPulseMeasurement() {
    resetPulseWindow();
    currentIrValue = 0;
    pulseStateStartMs = millis();
    pulseTimedOut = false;
    drainPulseFifo();
}

static bool pollPulseSensor() {
    particleSensor.check();
    while (particleSensor.available()) {
        currentIrValue = particleSensor.getIR();
        const uint32_t now = millis();
        if (currentIrValue >= kFingerIrThreshold) {
            lastFingerSeenMs = now;
            if (!pulseWindowActive) {
                pulseWindowActive = true;
                pulseWindowStartMs = now;
                lastBeatMs = 0;
                bpmSum = 0.0f;
                validBpmSamples = 0;
                detectedHeartbeatCount = 0;
                latestBpm = 0.0f;
                Serial.println("[PULSE] Finger detected; collecting 3 heartbeats");
            }
            if (checkForBeat(currentIrValue)) {
                ++detectedHeartbeatCount;
                if (lastBeatMs != 0) {
                    const uint32_t delta = now - lastBeatMs;
                    if (delta > 0) {
                        const float bpm = 60000.0f / static_cast<float>(delta);
                        if (bpm >= 40.0f && bpm <= 180.0f) {
                            latestBpm = bpm;
                            bpmSum += bpm;
                            ++validBpmSamples;
                            Serial.printf("[PULSE] beat %.1f BPM | heartbeats %d/%d | valid intervals %d/%d\n",
                                          bpm, detectedHeartbeatCount, kRequiredHeartbeats,
                                          validBpmSamples, kMinimumValidBpmSamples);
                        } else {
                            Serial.printf("[PULSE] ignored out-of-range beat: %.1f BPM\n", bpm);
                        }
                    }
                } else {
                    Serial.println("[PULSE] First heartbeat detected; waiting for next two intervals");
                }
                lastBeatMs = now;
            }
        }
        particleSensor.nextSample();
    }
    const uint32_t now = millis();
    if (pulseWindowActive && now - lastFingerSeenMs > kFingerLossTimeoutMs) {
        Serial.println("[PULSE] Finger contact lost; waiting for finger again");
        resetPulseWindow();
    }
    if (!pulseWindowActive && now - pulseStateStartMs >= kFingerWaitTimeoutMs) {
        Serial.println("[PULSE] TIMEOUT: no finger detected");
        pulseTimedOut = true;
        return false;
    }
    if (pulseWindowActive && now - pulseWindowStartMs >= kPulseMeasurementTimeoutMs &&
        (detectedHeartbeatCount < kRequiredHeartbeats ||
         validBpmSamples < kMinimumValidBpmSamples)) {
        Serial.printf("[PULSE] TIMEOUT: heartbeats=%d/%d valid intervals=%d/%d\\n",
                      detectedHeartbeatCount, kRequiredHeartbeats,
                      validBpmSamples, kMinimumValidBpmSamples);
        pulseTimedOut = true;
        return false;
    }
    return pulseWindowActive && detectedHeartbeatCount >= kRequiredHeartbeats &&
           validBpmSamples >= kMinimumValidBpmSamples;
}

static void beginHeartRateMeasurement() {
    startPulseMeasurement();
    enterState(MEASURE_HEART_RATE);
}

static void updatePulseUi() {
    if (millis() - lastDisplayUpdateMs >= 250) {
        lastDisplayUpdateMs = millis();
        showPulseScreen("MEASURE HEART RATE");
    }
}

// ------------------------- MPU6050 INITIALIZATION AND ACTIVITY -------------------------
// MPU6050 register-level driver. This deliberately avoids Adafruit Unified
// Sensor because its sensor_t typedef conflicts with esp_camera's sensor_t.
static constexpr uint8_t MPU6050_ADDR_LOW = 0x68;
static constexpr uint8_t MPU6050_ADDR_HIGH = 0x69;
static uint8_t mpuAddress = MPU6050_ADDR_LOW;

static bool mpuWriteRegister(uint8_t reg, uint8_t value) {
    Wire.beginTransmission(mpuAddress);
    Wire.write(reg);
    Wire.write(value);
    return Wire.endTransmission() == 0;
}

static bool mpuReadRegisters(uint8_t startReg, uint8_t *buffer, size_t length) {
    Wire.beginTransmission(mpuAddress);
    Wire.write(startReg);
    if (Wire.endTransmission(false) != 0) return false;

    const size_t received = Wire.requestFrom((uint8_t)mpuAddress, (uint8_t)length, (uint8_t)true);
    if (received != length) return false;

    for (size_t i = 0; i < length; ++i) buffer[i] = Wire.read();
    return true;
}

static int16_t combineBytes(uint8_t highByte, uint8_t lowByte) {
    return (int16_t)((uint16_t)highByte << 8 | lowByte);
}

static bool initMpu6050() {
    // Check the two standard MPU6050 I2C addresses.
    mpuAddress = MPU6050_ADDR_LOW;
    Wire.beginTransmission(mpuAddress);
    if (Wire.endTransmission() != 0) {
        mpuAddress = MPU6050_ADDR_HIGH;
        Wire.beginTransmission(mpuAddress);
        if (Wire.endTransmission() != 0) {
            Serial.println("[MPU6050] not detected at 0x68 or 0x69");
            return false;
        }
    }

    // Wake device; select internal 8 MHz oscillator.
    if (!mpuWriteRegister(0x6B, 0x00)) return false;
    delay(100);

    // DLPF_CFG=3 (44 Hz accel / 42 Hz gyro), +/-4g, +/-500 degrees/sec.
    if (!mpuWriteRegister(0x1A, 0x03)) return false;
    if (!mpuWriteRegister(0x1C, 0x08)) return false;
    if (!mpuWriteRegister(0x1B, 0x08)) return false;
    if (!mpuWriteRegister(0x19, 0x04)) return false; // 200 Hz sample rate

    uint8_t whoAmI = 0;
    if (!mpuReadRegisters(0x75, &whoAmI, 1)) return false;
    Serial.printf("[MPU6050] detected at 0x%02X, WHO_AM_I=0x%02X\n",
                  mpuAddress, whoAmI);

    // 0x68 = MPU6050; 0x74 = MPU6515, a closely related 6-axis
    // device with compatible accel/gyro output registers and scale factors.
    if (whoAmI == 0x68) {
        Serial.println("[MPU6050] MPU6050 identity confirmed");
        return true;
    }
    if (whoAmI == 0x74) {
        Serial.println("[MPU6050] MPU6515-compatible identity detected; using shared accel/gyro register map");
        return true;
    }

    Serial.printf("[MPU6050] unsupported WHO_AM_I value: 0x%02X\n", whoAmI);
    return false;
}

static void resetStepSequence(const char *reason) {
    if (completedSteps > 0) Serial.printf("[MPU] Step sequence reset: %s\\n", reason);
    completedSteps = 0;
    lastStepPeakMs = 0;
    previousStepIntervalMs = 0;
    motionBurstStartMs = 0;
    belowEndThresholdSinceMs = 0;
    motionBurstPeak = 0.0f;
    motionBurstActive = false;
}

static void registerCompletedStep(uint32_t stepTimeMs, uint32_t burstDurationMs) {
    if (burstDurationMs < kStepMinMotionMs || motionBurstPeak < kStepPeakThreshold) {
        Serial.printf("[MPU] Movement ignored: too short/weak (duration=%lu ms peak=%.2f)\\n",
                      (unsigned long)burstDurationMs, motionBurstPeak);
        return;
    }

    if (lastStepPeakMs != 0) {
        const uint32_t interval = stepTimeMs - lastStepPeakMs;
        if (interval < kStepMinIntervalMs || interval > kStepMaxIntervalMs) {
            Serial.printf("[MPU] Step rejected: interval %lu ms outside %lu-%lu ms\\n",
                          (unsigned long)interval,
                          (unsigned long)kStepMinIntervalMs,
                          (unsigned long)kStepMaxIntervalMs);
            // Treat this completed movement as a fresh first candidate.
            completedSteps = 1;
            previousStepIntervalMs = 0;
            lastStepPeakMs = stepTimeMs;
            Serial.printf("[MPU] 1/%u step done (new sequence)\\n", kRequiredSteps);
            return;
        }

        // Allow natural variation in hand movement speed; reject only highly
        // irregular timing rather than demanding metronomic cadence.
        if (previousStepIntervalMs != 0) {
            const float variation = fabsf((float)interval - previousStepIntervalMs) /
                                    (float)previousStepIntervalMs;
            if (variation > 0.60f) {
                Serial.printf("[MPU] Step cadence inconsistent (%.0f%%); restarting\\n",
                              variation * 100.0f);
                completedSteps = 1;
                previousStepIntervalMs = 0;
                lastStepPeakMs = stepTimeMs;
                Serial.printf("[MPU] 1/%u step done (new sequence)\\n", kRequiredSteps);
                return;
            }
        }
        previousStepIntervalMs = interval;
    } else {
        previousStepIntervalMs = 0;
    }

    lastStepPeakMs = stepTimeMs;
    if (completedSteps < kRequiredSteps) ++completedSteps;
    Serial.printf("[MPU] %u/%u step done | burst=%lu ms peak=%.2f\\n",
                  completedSteps, kRequiredSteps,
                  (unsigned long)burstDurationMs, motionBurstPeak);
}

static void pollMpu6050() {
    const uint32_t now = millis();
    if (lastMpuSampleMs != 0 && now - lastMpuSampleMs < kMpuSampleIntervalMs) return;
    lastMpuSampleMs = now;

    uint8_t raw[14];
    if (!mpuReadRegisters(0x3B, raw, sizeof(raw))) {
        if (lastStepPeakMs != 0 && now - lastStepPeakMs > kStepGapTimeoutMs)
            resetStepSequence("sensor read gap");
        static uint32_t lastErrorLogMs = 0;
        if (now - lastErrorLogMs >= 1000) {
            Serial.println("[MPU] I2C read failed; sample ignored");
            lastErrorLogMs = now;
        }
        return;
    }

    const int16_t rawAx = combineBytes(raw[0], raw[1]);
    const int16_t rawAy = combineBytes(raw[2], raw[3]);
    const int16_t rawAz = combineBytes(raw[4], raw[5]);
    const int16_t rawGx = combineBytes(raw[8], raw[9]);
    const int16_t rawGy = combineBytes(raw[10], raw[11]);
    const int16_t rawGz = combineBytes(raw[12], raw[13]);

    const float ax = (rawAx / 8192.0f) * 9.80665f;
    const float ay = (rawAy / 8192.0f) * 9.80665f;
    const float az = (rawAz / 8192.0f) * 9.80665f;
    const float gx = (rawGx / 65.5f) * (PI / 180.0f);
    const float gy = (rawGy / 65.5f) * (PI / 180.0f);
    const float gz = (rawGz / 65.5f) * (PI / 180.0f);

    const float accelerationMagnitude = sqrtf(ax*ax + ay*ay + az*az);
    latestGyroMagnitude = sqrtf(gx*gx + gy*gy + gz*gz);

    if (!gravityEstimateReady) {
        gravityMagnitudeEstimate = accelerationMagnitude;
        gravityEstimateReady = true;
    } else {
        gravityMagnitudeEstimate += kGravityFilterAlpha *
                                    (accelerationMagnitude - gravityMagnitudeEstimate);
    }

    latestDynamicAcceleration = fabsf(accelerationMagnitude - gravityMagnitudeEstimate);
    const float activitySignal = latestDynamicAcceleration +
                                 latestGyroMagnitude * kGyroContribution;
    filteredActivitySignal += kActivityFilterAlpha *
                              (activitySignal - filteredActivitySignal);

    // One step is one deliberate movement burst followed by a short settled
    // period. This prevents every small local fluctuation from becoming a step.
    if (!motionBurstActive) {
        if (filteredActivitySignal >= kStepStartThreshold) {
            motionBurstActive = true;
            motionBurstStartMs = now;
            motionBurstPeak = filteredActivitySignal;
            belowEndThresholdSinceMs = 0;
        }
    } else {
        if (filteredActivitySignal > motionBurstPeak)
            motionBurstPeak = filteredActivitySignal;

        if (filteredActivitySignal <= kStepEndThreshold) {
            if (belowEndThresholdSinceMs == 0) belowEndThresholdSinceMs = now;

            if (now - belowEndThresholdSinceMs >= kStepSettleMs) {
                const uint32_t burstDuration = belowEndThresholdSinceMs - motionBurstStartMs;
                const uint32_t stepTime = motionBurstStartMs + burstDuration / 2;
                registerCompletedStep(stepTime, burstDuration);

                motionBurstActive = false;
                motionBurstStartMs = 0;
                belowEndThresholdSinceMs = 0;
                motionBurstPeak = 0.0f;
            }
        } else {
            belowEndThresholdSinceMs = 0;
        }
    }

    if (lastStepPeakMs != 0 && now - lastStepPeakMs > kStepGapTimeoutMs &&
        !motionBurstActive) {
        resetStepSequence("next step did not arrive in time");
    }

    static uint32_t lastDebugMs = 0;
    if (now - lastDebugMs >= 250) {
        Serial.printf("[MPU] dyn=%.2f gyro=%.2f signal=%.2f burst=%s steps=%u/%u\\n",
                      latestDynamicAcceleration, latestGyroMagnitude,
                      filteredActivitySignal, motionBurstActive ? "YES" : "NO",
                      completedSteps, kRequiredSteps);
        lastDebugMs = now;
    }
}

static void updateActivityDisplay() {
    if (millis() - lastActivityDisplayMs >= 250) {
        lastActivityDisplayMs = millis();
        showActivityScreen();
    }
}

// ------------------------- ALARM / TRIGGER -------------------------
static void stopBuzzer() {
    buzzerIsOn = false;
    setBuzzer(false);
}

static void updateBuzzer() {
    const uint32_t now = millis();
    if (now - lastBuzzerToggleMs >= 300) {
        lastBuzzerToggleMs = now;
        buzzerIsOn = !buzzerIsOn;
        setBuzzer(buzzerIsOn);
    }
}

static void handleWaitingForTrigger() {
    const bool triggerReleased = digitalRead(START_TRIGGER_PIN) == HIGH;
    if (triggerReleased) {
        triggerLatched = false;
    } else if (!triggerLatched) {
        triggerLatched = true;
        Serial.println("[TRIGGER] Jumper trigger received");
        enterState(ALARM_RINGING);
    }
}

// ------------------------- SETUP -------------------------
void setup() {
    Serial.begin(115200);
    delay(1200);
    Serial.println();
    Serial.println("=== SMART ALARM CLOCK: ESP32-CAM + TinyML + MAX30102 ===");
    Serial.printf("[SYS] chip=%s PSRAM=%s (%u bytes free)\n",
                  ESP.getChipModel(), psramFound() ? "yes" : "no",
                  static_cast<unsigned>(ESP.getFreePsram()));

    pinMode(kFlashLedPin, OUTPUT);
    digitalWrite(kFlashLedPin, LOW);

    pinMode(BUZZER_PIN, OUTPUT);
    setBuzzer(false);

    pinMode(START_TRIGGER_PIN, INPUT_PULLUP);
    // If the jumper is already fitted during reset, require it to be removed
    // before accepting a new trigger. This prevents an immediate repeat alarm.
    triggerLatched = (digitalRead(START_TRIGGER_PIN) == LOW);

    Wire.begin(I2C_SDA_PIN, I2C_SCL_PIN);
    Wire.setClock(50000);

    oledReady = display.begin(SSD1306_SWITCHCAPVCC, OLED_ADDRESS);
    if (oledReady) {
        Serial.println("[OLED] initialized at 0x3C");
        showScreen("SMART ALARM CLOCK", "Starting sensors...");
    } else {
        Serial.println("[OLED] initialization failed; continuing with Serial output");
    }

    Serial.println("[MAX30102] initializing...");
    maxReady = particleSensor.begin(Wire, I2C_SPEED_STANDARD);
    if (!maxReady) {
        Serial.println("[FATAL] MAX30102 initialization failed");
        showScreen("MAX30102 ERROR", "Check sensor wiring", "I2C address should", "be 0x57");
        while (true) delay(1000);
    }

    // Use the same known-working default setup as the standalone sensor test.
    particleSensor.setup();
    particleSensor.setPulseAmplitudeRed(0x0A);
    particleSensor.setPulseAmplitudeIR(0x1F);
    particleSensor.setPulseAmplitudeGreen(0);
    Serial.println("[MAX30102] initialized successfully");

    Serial.println("[MPU6050] initializing...");

    Wire.setClock(50000);
    delay(50);

    mpuReady = initMpu6050();
    if (!mpuReady) {
        Serial.println("[FATAL] MPU6050 initialization failed");
        showScreen("MPU6050 ERROR", "Check VCC/GND/SDA/SCL", "Try I2C address", "0x68 or 0x69");
        while (true) delay(1000);
    }

    if (!initCamera()) {
        Serial.println("[FATAL] Camera initialization failed");
        showScreen("CAMERA ERROR", "Camera init failed");
        while (true) delay(1000);
    }

    if (!initModel()) {
        Serial.println("[FATAL] Person model initialization failed");
        showScreen("MODEL ERROR", "TinyML init failed");
        while (true) delay(1000);
    }

    Serial.println("[READY] Waiting for GPIO13 jumper trigger.");
    enterState(WAITING_FOR_TRIGGER);
}

// ------------------------- MAIN LOOP -------------------------
void loop() {
    switch (systemState) {
        case WAITING_FOR_TRIGGER:
            handleWaitingForTrigger();
            break;

        case ALARM_RINGING: {
            updateBuzzer();
            bool confirmedPerson = false;
            runPersonDetection(confirmedPerson);

            if (confirmedPerson) {
                Serial.println("[PERSON] Confirmed by 3 consecutive frames. Stopping alarm.");
                stopBuzzer();
                digitalWrite(kFlashLedPin, LOW);
                beginHeartRateMeasurement();
            }
            break;
        }

        case MEASURE_HEART_RATE:
            if (pollPulseSensor()) {
                acceptedHeartRateBpm = bpmSum / static_cast<float>(validBpmSamples);
                Serial.printf("[PULSE] Accepted heart rate: %.1f BPM\n", acceptedHeartRateBpm);
                enterState(DETECT_ACTIVITY);
            } else {
                updatePulseUi();
            }
            break;

        case DETECT_ACTIVITY:
            pollMpu6050();
            updateActivityDisplay();

            if (completedSteps >= kRequiredSteps) {
                Serial.println("[MPU] 5 walking-like steps verified");
                enterState(ROUTINE_COMPLETE);
            }
            break;

        case ROUTINE_COMPLETE:
            if (millis() - stateStartMs >= kDoneScreenMs) {
                enterState(WAITING_FOR_TRIGGER);
            }
            break;
    }
}
