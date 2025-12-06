import cv2
from darkflow.net.build import TFNet
import os

options = {
    'model': './cfg/yolo.cfg',        # specifying the path of model
    'load': './bin/yolov2.weights',   # weights
    'threshold': 0.3                  # minimum confidence factor to create a box, greater than 0.3 good
}

tfnet = TFNet(options)
input_path = os.getcwd() + "/test_images/"
output_path = os.getcwd() + "/output_images/"


def detect_vehicles(image_filename):
    global tfnet, input_path, output_path
    img = cv2.imread(input_path + image_filename, cv2.IMREAD_COLOR)
    # img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = tfnet.return_predict(img)
    # print(result)
    for vehicle in result:
        label = vehicle['label']   # extracting label
        if label == "car" or label == "bus" or label == "bike" or label == "truck" or label == "rickshaw":    # drawing box and writing label
            top_left = (vehicle['topleft']['x'], vehicle['topleft']['y'])
            bottom_right = (vehicle['bottomright']['x'], vehicle['bottomright']['y'])
            img = cv2.rectangle(img, top_left, bottom_right, (0, 255, 0), 3)    # green box of width 5
            img = cv2.putText(img, label, top_left, cv2.FONT_HERSHEY_COMPLEX, 0.5, (0, 0, 0), 1)   # image, label, position, font, font scale, colour: black, line width
    output_filename = output_path + "output_" + image_filename
    cv2.imwrite(output_filename, img)
    print('Output image stored at:', output_filename)
    # plt.imshow(img)
    # plt.show()
    # return result


for filename in os.listdir(input_path):
    if filename.endswith(".png") or filename.endswith(".jpg") or filename.endswith(".jpeg"):
        detect_vehicles(filename)
print("Done!")