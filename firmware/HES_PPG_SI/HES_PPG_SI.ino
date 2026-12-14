/* HES PPG SI | Mega 2560 | A0 waveform, A1 beat, GC9A01A.
 * S, X, P commands end in LF. Local results after END on USB and Serial1.
 * Legacy R packets are rejected to prevent overwriting the board estimate.
 * Use StressSI.h from this sketch folder. No PC calculation required.
 */
#include "StressSI.h"
#include <Arduino.h>
#include <SPI.h>
#include <Adafruit_GFX.h>
#include <Adafruit_GC9A01A.h>
#include <avr/interrupt.h>
#include <util/atomic.h>

#if !defined(__AVR_ATmega2560__)
#error "Select Arduino Mega or Mega 2560"
#endif

const uint8_t PPG_PIN = A0, BEAT_PIN = A1;
// Sensor Beat output is nominally 0/3.3 V: use hysteresis with DEFAULT ~5 V AREF.
const uint16_t BEAT_HIGH_THRESHOLD = 400, BEAT_LOW_THRESHOLD = 200;
volatile bool beatHigh = false;
volatile uint16_t beatMin = 1023, beatMax = 0;
const uint8_t TFT_CS = 10, TFT_DC = 9, TFT_RST = 8;
const uint16_t FS = 64, DURATION = 30, TOTAL = FS * DURATION;
const uint32_t USB_BAUD = 115200, BT_BAUD = 9600;
const uint32_t SAMPLE_US = 1000000UL / FS;
const uint32_t TIMER_CLOCK = F_CPU / 8UL;
static_assert(TIMER_CLOCK / FS == 31250UL && SAMPLE_US == 15625UL,
              "Expected 16 MHz Mega 2560 with 64 Hz Timer1");
static_assert(TIMER_CLOCK % FS == 0, "Timer1 period must divide evenly");
static_assert(TIMER_CLOCK / FS <= 65536UL, "Timer1 period exceeds 16 bits");
Adafruit_GC9A01A tft(TFT_CS, TFT_DC, TFT_RST);

// ISR producer / main-loop consumer. 127 usable entries = 1.98 s backlog.
// Publish head only after both fields are written; 8-bit indices are atomic on AVR.
const uint8_t QUEUE_SIZE = 128, QUEUE_MASK = QUEUE_SIZE - 1;
struct Sample { uint16_t index; uint16_t adc; };
volatile Sample queueData[QUEUE_SIZE];
volatile uint8_t head = 0, tail = 0, queueHighWater = 0;
volatile uint16_t tick = 0, adcCount = 0, queueDrops = 0, timerMissed = 0;
volatile uint32_t acquisitionStartUs = 0;
volatile bool acquisitionDone = false;
bool measuring = false;
static_assert(FS==64 && TOTAL==HES::N,"SI expects 64 Hz for 30 seconds");
struct CommandBuffer { char text[48]; uint8_t len; bool overflow; };
CommandBuffer btCommand = {{0},0,false}, usbCommand = {{0},0,false};
void receiveCommands(Stream &port, CommandBuffer &buf);
uint16_t sent = 0;

// LCD state. Graph is downsampled for display only; transmitted samples are not.
const int GX = 30, GY = 95, GW = 180, GH = 65;
const int ADC_GRAPH_MIN = 0, ADC_GRAPH_MAX = 675;
int graphX = GX, previousY = GY + GH / 2;
bool graphStarted = false;
uint8_t displayedSecond = 0, displayedProgress = 0;
uint32_t lastLCDMs = 0;
uint16_t latestADC = 0;
bool haveADC = false;

ISR(TIMER1_COMPA_vect) {
    // Detect skipped complete timer periods rather than inventing catch-up ADC values.
    // Slot 0 is the first scheduled compare (15.625 ms after timer start).
    uint32_t elapsed = micros() - acquisitionStartUs;
    uint32_t periods = elapsed / SAMPLE_US;
    uint16_t slot = tick;
    // 0.5 ms tolerance around compare boundaries handles micros() granularity.
    if (periods > 0 && (periods - 1UL) > slot) {
        uint32_t expected = (elapsed + 500UL) / SAMPLE_US - 1UL;
        if (expected >= TOTAL) expected = TOTAL;
        if (expected > slot) {
            timerMissed += uint16_t(expected - slot);
            slot = uint16_t(expected);
        }
    }
    if (slot >= TOTAL) {
        TIMSK1 &= ~_BV(OCIE1A);
        TCCR1B = 0;
        acquisitionDone = true;
        return;
    }
    // Discard the first conversion after each ADC mux switch to minimize carry-over.
    analogRead(PPG_PIN);
    const uint16_t adc = analogRead(PPG_PIN);
    analogRead(BEAT_PIN);
    const uint16_t beatADC = analogRead(BEAT_PIN);
    if(beatADC >= BEAT_HIGH_THRESHOLD) beatHigh = true;
    else if(beatADC <= BEAT_LOW_THRESHOLD) beatHigh = false;
    if(beatADC < beatMin) beatMin=beatADC;
    if(beatADC > beatMax) beatMax=beatADC;
    const uint16_t packed = adc | (beatHigh ? 0x400U : 0U);
    ++adcCount;
    const uint8_t next = (head + 1) & QUEUE_MASK;
    if (next == tail) ++queueDrops;
    else {
        queueData[head].index = slot;
        queueData[head].adc = packed;
        head = next;
        uint8_t depth = (head - tail) & QUEUE_MASK;
        if (depth > queueHighWater) queueHighWater = depth;
    }
    tick = slot + 1;
    if (tick >= TOTAL) {
        TIMSK1 &= ~_BV(OCIE1A);
        TCCR1B = 0;
        acquisitionDone = true;
    }
}

void centerText(const char *s, int y, uint8_t size, uint16_t color) {
    int16_t x1, y1; uint16_t w, h;
    tft.setTextSize(size); tft.setTextColor(color);
    tft.getTextBounds(s, 0, y, &x1, &y1, &w, &h);
    tft.setCursor((240 - w) / 2 - x1, y); tft.print(s);
}

void readyScreen() {
    tft.fillScreen(GC9A01A_BLACK);
    centerText("PPG MONITOR", 45, 2, GC9A01A_WHITE);
    centerText("READY", 105, 3, GC9A01A_GREEN);
    centerText("Send S to start", 165, 1, GC9A01A_WHITE);
}

void measurementScreen() {
    tft.fillScreen(GC9A01A_BLACK);
    centerText("MEASURING", 40, 2, GC9A01A_GREEN);
    // Fixed-width digits use opaque background, no rectangle erase every second.
    tft.setTextSize(2); tft.setTextColor(GC9A01A_WHITE, GC9A01A_BLACK);
    tft.setCursor(72, 65); tft.print("00 / 30s");
    tft.drawRect(GX-1, GY-1, GW+2, GH+2, GC9A01A_WHITE);
    tft.drawRect(44, 175, 152, 10, GC9A01A_WHITE);
    centerText("64 Hz", 200, 1, GC9A01A_WHITE);
}

void finishedScreen(bool aborted, uint16_t totalSent) {
    tft.fillScreen(GC9A01A_BLACK);
    centerText("PPG MONITOR", 45, 2, GC9A01A_WHITE);
    const bool complete = !aborted && totalSent == TOTAL;
    centerText(aborted ? "ABORTED" : complete ? "COMPLETE" : "GAPS", 100, 3,
               complete ? GC9A01A_GREEN : GC9A01A_YELLOW);
    char line[26]; snprintf(line, sizeof(line), "Sent: %u / %u", totalSent, TOTAL);
    centerText(line, 145, 1, GC9A01A_WHITE);
    centerText("Send S to start", 175, 1, GC9A01A_WHITE);
}

void drawGraph(uint16_t value) {
    value = constrain(value, ADC_GRAPH_MIN, ADC_GRAPH_MAX);
    int y = map(value, ADC_GRAPH_MIN, ADC_GRAPH_MAX, GY+GH-1, GY);
    tft.drawFastVLine(graphX, GY, GH, GC9A01A_BLACK);
    if (graphStarted) tft.drawLine(graphX-1, previousY, graphX, y, GC9A01A_GREEN);
    else tft.drawPixel(graphX, y, GC9A01A_GREEN);
    previousY = y; graphStarted = true;
    if (++graphX >= GX+GW) { graphX = GX; graphStarted = false; }
}

void updateLCD() {
    uint16_t slots;
    ATOMIC_BLOCK(ATOMIC_RESTORESTATE) { slots = tick; }
    uint8_t sec = min(uint16_t(DURATION), uint16_t(slots / FS));
    if (sec != displayedSecond) {
        displayedSecond = sec;
        // Only overwrite the two digits that actually change.
        char digits[4]; snprintf(digits, sizeof(digits), "%02u", sec);
        tft.setTextSize(2); tft.setTextColor(GC9A01A_WHITE, GC9A01A_BLACK);
        tft.setCursor(72, 65); tft.print(digits);
        uint8_t progress = uint16_t(sec) * 150 / DURATION;
        if (progress > displayedProgress) {
            tft.fillRect(45 + displayedProgress, 176, progress - displayedProgress, 8, GC9A01A_GREEN);
            displayedProgress = progress;
        }
    }
    // LCD graph uses latest sample, independent of acquisition/serial throughput.
    uint32_t now = millis();
    if (haveADC && now - lastLCDMs >= 50UL) { lastLCDMs = now; drawGraph(latestADC); }
}

void drainQueue() {
    while (tail != head) {
        // HEX index <= 77F, packed ADC + Beat <= 7FF; comma + LF = at most 8 bytes.
        // Wait without dropping if a UART TX buffer is temporarily busy.
        if (Serial1.availableForWrite() < 8 || Serial.availableForWrite() < 8) return;
        uint8_t pos = tail;
        uint16_t index = queueData[pos].index, adc = queueData[pos].adc;
        char packet[9];
        int len = snprintf(packet, sizeof(packet), "%X,%X\n", index, adc);
        Serial1.write(reinterpret_cast<const uint8_t *>(packet), len);
        Serial.write(reinterpret_cast<const uint8_t *>(packet), len);
        latestADC = adc & 0x3FFU; haveADC = true;
        HES::push(index,latestADC);
        tail = (pos + 1) & QUEUE_MASK;
        ++sent;
    }
}

void startMeasurement() {
    if (measuring) return;
    HES::reset(); sent = 0; haveADC = false; graphX = GX; graphStarted = false;
    displayedSecond = displayedProgress = 0;
    measurementScreen();
    // START is sent before starting Timer1, so the first data never precedes it.
    Serial1.println(F("START")); Serial.println(F("START"));
    Serial1.println(F("FMT,B1")); Serial.println(F("FMT,B1"));
    lastLCDMs = millis(); measuring = true;
    ATOMIC_BLOCK(ATOMIC_RESTORESTATE) {
        TCCR1A = 0; TCCR1B = 0; TIMSK1 = 0; TCNT1 = 0;
        head = tail = queueHighWater = 0;
        tick = adcCount = queueDrops = timerMissed = 0;
        beatHigh=false; beatMin=1023; beatMax=0;
        acquisitionDone = false;
        OCR1A = uint16_t(TIMER_CLOCK / FS - 1UL);
        TIFR1 = _BV(OCF1A);  // clear an old pending compare flag
        acquisitionStartUs = micros();
        TIMSK1 = _BV(OCIE1A);
        TCCR1B = _BV(WGM12) | _BV(CS11);  // CTC, prescale 8, OCR1A=31249
    }
}

void sendSI(Stream &out, const char *reason) {
    if(reason) {out.print(F("SI,HOLD,")); out.println(reason); return;}
    out.print(F("SI,OK,")); out.print(HES::si,4);
    out.print(','); out.print(HES::root30,4);
    out.print(','); out.print(HES::estimate60,4);
    out.print(','); out.print(HES::bpm,1);
    out.print(','); out.println(HES::intervals);
}

// Prototype display thresholds for estimated 60 s sqrt(SI), not raw SI.
constexpr float SI_CAUTION = 5.0f;
constexpr float SI_HIGH = 6.0f;
static_assert(SI_CAUTION < SI_HIGH, "Invalid display thresholds");

void selectResultStyle(float value, const char *&label, uint16_t &color) {
    if (value >= SI_HIGH) {
        label = "HIGH"; color = GC9A01A_RED;
    } else if (value >= SI_CAUTION) {
        label = "MODERATE"; color = GC9A01A_YELLOW;
    } else {
        label = "LOW"; color = GC9A01A_GREEN;
    }
}

void resultRing(uint16_t color) {
    for (int r=112; r<=116; ++r) tft.drawCircle(120,120,r,color);
}

void localResult(const char *reason) {
    if (!reason && (!isfinite(HES::estimate60) || HES::estimate60 <= 0))
        reason = "INVALID";
    sendSI(Serial,reason); sendSI(Serial1,reason);
    tft.fillScreen(GC9A01A_BLACK);
    if(reason) {
        resultRing(GC9A01A_WHITE);
        centerText("RETRY",55,3,GC9A01A_WHITE);
        centerText(reason,107,2,GC9A01A_WHITE);
        centerText("Check sensor / retry",155,1,GC9A01A_WHITE);
    } else {
        char number[16], line[28];
        const char *label;
        uint16_t color;
        const float value = HES::estimate60;
        selectResultStyle(value,label,color);
        resultRing(color);
        centerText("60s EST sqrtSI",53,2,GC9A01A_WHITE);
        dtostrf(value,1,2,number);
        // A reading just below a threshold could otherwise round up to it.
        const float upper = value < SI_CAUTION ? SI_CAUTION : SI_HIGH;
        dtostrf(upper,1,2,line);
        if (value < upper && strcmp(number,line)==0) {
            number[0]='<';
            dtostrf(upper,1,2,number+1);
        }
        centerText(number,76,strlen(number)<=5 ? 6 : 5,color);
        centerText(label,130,3,color);
        tft.drawFastHLine(53,159,134,GC9A01A_WHITE);
        dtostrf(HES::root30,1,2,number);
        snprintf(line,sizeof(line),"30s sqrtSI %s",number);
        centerText(line,168,1,GC9A01A_WHITE);
        dtostrf(HES::bpm,1,1,number);
        snprintf(line,sizeof(line),"%s BPM",number);
        centerText(line,182,2,GC9A01A_WHITE);
    }
    centerText("S : RESTART",207,1,GC9A01A_WHITE);
}

void finishMeasurement(bool aborted) {
    uint16_t acquired, dropped, missed; uint8_t high;
    ATOMIC_BLOCK(ATOMIC_RESTORESTATE) {
        TIMSK1 &= ~_BV(OCIE1A); TCCR1B = 0;
        acquired = adcCount; dropped = queueDrops; missed = timerMissed;
        high = queueHighWater; acquisitionDone = true;
        if (aborted) tail = head;  // discard unsent queue on user stop
    }
    measuring = false;

    // END/ABORT follows the last queued packet. No extra data lines before it.
    Serial1.println(aborted ? F("ABORT") : F("END"));
    Serial.println(aborted ? F("ABORT") : F("END"));
    // USB-only diagnostics, after END; the dashboard ignores these outside collection.
    Serial.print(F("Acquired=")); Serial.print(acquired);
    Serial.print(F(" Sent=")); Serial.print(sent);
    Serial.print(F(" TimerMissed=")); Serial.print(missed);
    Serial.print(F(" QueueDrops=")); Serial.print(dropped);
    Serial.print(F(" QueueHighWater=")); Serial.print(high);
    Serial.print(F(" BeatADCMin=")); Serial.print(beatMin);
    Serial.print(F(" BeatADCMax=")); Serial.println(beatMax);
    if(aborted){ finishedScreen(true,sent); return; }
    if(sent!=TOTAL || acquired!=TOTAL || dropped || missed) {localResult("GAPS"); return;}
    localResult(HES::compute());
}

void handleCommand(const char *command, Stream &port) {
    if(!strcmp(command,"S")&&!measuring){startMeasurement();return;}
    if(!strcmp(command,"X")&&measuring){finishMeasurement(true);return;}
    if(!strcmp(command,"P")&&!measuring){Serial1.println(F("PONG"));Serial.println(F("PONG"));return;}
    // Dashboard scores use a different scale. Never replace local sqrtSI.
    if(!strncmp(command,"R,",2)) port.println(F("RACK,ERR"));
}

void receiveCommands(Stream &port, CommandBuffer &buf) {
    while(port.available()>0){
        char c=char(port.read());if(c=='\r')continue;
        if(c=='\n'){
            if(!buf.overflow&&buf.len){buf.text[buf.len]=0;handleCommand(buf.text,port);}
            buf.len=0;buf.overflow=false;
        }else if(!buf.overflow){if(buf.len<sizeof(buf.text)-1)buf.text[buf.len++]=c;else buf.overflow=true;}
    }
}

void setup() {
    pinMode(PPG_PIN, INPUT); pinMode(BEAT_PIN, INPUT); analogReference(DEFAULT);
    // Initialize ADC outside the ISR (first conversion is slower).
    analogRead(PPG_PIN); analogRead(BEAT_PIN);
    pinMode(53, OUTPUT); digitalWrite(53, HIGH); // Mega hardware SPI master
    Serial.begin(USB_BAUD); Serial1.begin(BT_BAUD);
    tft.begin(); tft.setRotation(0); tft.setTextWrap(false);
    readyScreen(); Serial.println(F("HES Timer1 ready"));
}

void loop() {
    receiveCommands(Serial1,btCommand); receiveCommands(Serial,usbCommand);
    if (!measuring) return;
    drainQueue();
    if (acquisitionDone && tail == head) { finishMeasurement(false); return; }
    // Prioritize draining if LCD ever falls behind. ISR still samples at 64 Hz.
                                                                                                                                                                
                                                                                                                                                                    if (((head - tail) & QUEUE_MASK) < 16) updateLCD();
    drainQueue();
}

