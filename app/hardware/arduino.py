"""
Arduino RGB LED Ring Controller
Controls LED ring colors based on detected mind state
"""
import serial
import serial.tools.list_ports
import time
import yaml

class ArduinoLEDController:
    def __init__(self, port=None, baud_rate=9600):
        self.port = port
        self.baud_rate = baud_rate
        self.serial_connection = None
        self.connected = False
        
        # Load LED color mapping from config
        with open('config/runtime.yaml', 'r') as f:
            config = yaml.safe_load(f)
        
        self.led_colors = config['arduino']['led_colors']
        self.enabled = config['arduino']['enabled']
        
        if self.enabled:
            self.connect()
    
    def find_arduino_port(self):
        """Auto-detect Arduino port"""
        ports = serial.tools.list_ports.comports()
        for port in ports:
            # Look for Arduino
            if 'Arduino' in port.description or 'CH340' in port.description:
                return port.device
        return None
    
    def connect(self):
        """Connect to Arduino"""
        try:
            # Auto-detect port if not specified
            if self.port is None or self.port == 'auto':
                self.port = self.find_arduino_port()
            
            if self.port is None:
                print("⚠️  Arduino not found. LED control disabled.")
                self.connected = False
                return False
            
            # Establish serial connection
            self.serial_connection = serial.Serial(
                self.port, 
                self.baud_rate, 
                timeout=1
            )
            time.sleep(2)  # Wait for Arduino to reset
            
            self.connected = True
            print(f"✓ Connected to Arduino on {self.port}")
            
            # Test with a color
            self.set_color("#0000FF")  # Blue test
            
            return True
            
        except Exception as e:
            print(f"⚠️  Failed to connect to Arduino: {e}")
            print("   LED control disabled.")
            self.connected = False
            return False
    
    def hex_to_rgb(self, hex_color):
        """Convert hex color to RGB tuple"""
        hex_color = hex_color.lstrip('#')
        return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
    
    def set_color(self, hex_color):
        """Set LED ring color"""
        if not self.connected or self.serial_connection is None:
            return False
        
        try:
            r, g, b = self.hex_to_rgb(hex_color)
            
            # Send RGB values to Arduino
            # Format: "R,G,B\n"
            command = f"{r},{g},{b}\n"
            self.serial_connection.write(command.encode())
            
            return True
        except Exception as e:
            print(f"Error setting LED color: {e}")
            return False
    
    def set_mind_state(self, mind_state):
        """Set LED color based on mind state"""
        if mind_state in self.led_colors:
            color = self.led_colors[mind_state]
            print(f"💡 Setting LED to {color} for {mind_state}")
            return self.set_color(color)
        else:
            print(f"⚠️  Unknown mind state: {mind_state}")
            return False
    
    def disconnect(self):
        """Disconnect from Arduino"""
        if self.serial_connection:
            self.serial_connection.close()
            self.connected = False
            print("✓ Disconnected from Arduino")
    
    def __del__(self):
        """Cleanup on deletion"""
        self.disconnect()

# Example Arduino Sketch (to upload to Arduino):
"""
// RGB LED Ring Controller
// Controls WS2812B or similar RGB LED ring

#include <FastLED.h>

#define LED_PIN     6
#define NUM_LEDS    12  // Adjust based on your LED ring
#define BRIGHTNESS  50

CRGB leds[NUM_LEDS];

void setup() {
  Serial.begin(9600);
  FastLED.addLeds<WS2812B, LED_PIN, GRB>(leds, NUM_LEDS);
  FastLED.setBrightness(BRIGHTNESS);
  
  // Set all LEDs to off
  fill_solid(leds, NUM_LEDS, CRGB::Black);
  FastLED.show();
}

void loop() {
  if (Serial.available() > 0) {
    // Read RGB values: "R,G,B\\n"
    int r = Serial.parseInt();
    int g = Serial.parseInt();
    int b = Serial.parseInt();
    
    // Set all LEDs to this color
    fill_solid(leds, NUM_LEDS, CRGB(r, g, b));
    FastLED.show();
  }
}
"""
