# ESP32-C3 infrared transmitter

The [breadboard drawing and schematic](ir-transmitter-layout.pdf) records design revision 02. The [train photograph](complete-train.png) shows the electronics in their operating positions. The first six seconds of the [demonstration](../train-demonstration.mp4) label the PowerCore, the C3 transmitter assembly and the leading Nano car.

| Connection | Function |
| --- | --- |
| C3 GPIO3 through five nominal 220 Ω resistors in series to the NPN base | Sets base drive for the infrared pulses. The series resistance totals 1.1 kΩ. |
| NPN base through 10 kΩ to ground | Pulls the base low when the GPIO is inactive. |
| USB-derived 5 V through 220 Ω to the infrared LED anode | Limits LED current. The cathode connects to the collector and the emitter connects to ground. |
| IR LED facing the LEGO receiver | Sends channel 1 commands to the blue output. Both train motors share that output through stacked connectors. |

The drawing was made before assembly. During the November 11 bench check, the LED-series resistor and base pulldown were found interchanged and corrected. A subsequent pulse produced 3.5 V across the nominal 220 Ω LED resistor (about 15.9 mA), returning to zero afterward. Later tests demonstrated motor response on the assembled train. The exact transistor part number and final breadboard hole positions were not independently verified.

![Bench breadboard with the ESP32-C3 at the top and infrared driver components below](wiredup.jpg)

*Corrected transmitter breadboard. The vertical 220 Ω resistor directly above the infrared LED limits its current. The 10 kΩ resistor beside the transistor pulls the base to ground. See the [schematic](ir-transmitter-layout.pdf) for the circuit connections.*

On the train, the PowerCore 20100 supplied both boards over USB. The LEGO battery box supplied the receiver and motors from six AAA NiMH cells.
