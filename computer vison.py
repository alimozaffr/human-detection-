import cv2

# Load image
image = cv2.imread('C:/Users/ASUS/Desktop/Ps project/scarface/images (3).jpeg')

# Check if image is impty 
if image is None:
    print("Image not found")
    exit()

# resize image important to enhanche deterction 
image = cv2.resize(image, (800, 800))

#  humen detector
hog = cv2.HOGDescriptor()
hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

# Detect persons
boxes, weights = hog.detectMultiScale(
    image,
    winStride=(8, 8),
    padding=(4, 4),
    scale=1.05
)


print(boxes)

# green rectangles on human 
for (x, y, w, h) in boxes:
    cv2.rectangle(
        image,
        (x, y),
        (x + w, y + h),
        (0, 0, 200),
        3
    )
    cv2.putText(
        image,
        "Person",
        (x+2, y +30),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )
# Show image with name detection 
cv2.imshow("Detection", image)

cv2.waitKey(0) #press any key to close
cv2.destroyAllWindows() # close open cv 