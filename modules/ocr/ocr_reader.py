import cv2
import easyocr

class OCRReader:


def __init__(self):
    print("Loading OCR model...")
    self.reader = easyocr.Reader(['en'], gpu=False)
    print("OCR model loaded successfully!")

def preprocess(self, frame):

    # Resize frame
    frame = cv2.resize(frame, (800, 600))

    # Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Reduce noise
    gray = cv2.GaussianBlur(gray, (3,3), 0)

    return gray


def run(self, frame):

    processed = self.preprocess(frame)

    # Show processed frame
    cv2.imshow("Processed", processed)

    results = self.reader.readtext(processed)

    detected_text = []

    for result in results:
        text = result[1]
        confidence = result[2]

        if confidence > 0.40:
            detected_text.append(text)

    if detected_text:
        return " ".join(detected_text)

    return "No text detected"


# Testing with Laptop Camera

if **name** == "**main**":

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Camera not working")
    exit()

ocr = OCRReader()

print("\nCamera started")
print("Press SPACE to capture text")
print("Press ESC to exit\n")

while True:

    ret, frame = camera.read()

    if not ret:
        print("Failed to grab frame")
        break

    cv2.imshow("Camera", frame)

    key = cv2.waitKey(30) & 0xFF

    # SPACE pressed
    if key == ord(' '):
        print("\nCapturing frame for OCR...")
        text = ocr.run(frame)
        print("Detected Text:", text)

    # ESC pressed
    elif key == 27:
        print("Exiting program...")
        break

camera.release()
cv2.destroyAllWindows()
