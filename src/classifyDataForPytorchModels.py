import os

# set up the paths to the images and labels folders, and the NOK and OK folders
# images_path = './data/pyscle-yolo-v2/images'
# labels_path = './data/pyscle-yolo-v2/labels'
# nok_path = './data/pyscle-yolo-v2/Images/NOK'
# ok_path = './data/pyscle-yolo-v2/Images/OK'

images_path = './data/psycle-yolo/images'
labels_path = './data/psycle-yolo/labels'
nok_path = './data/psycle-yolo/Images/NOK'
ok_path = './data/psycle-yolo/Images/OK'

# get the list of image files
image_files = os.listdir(images_path)

# iterate through the image files
for image_file in image_files:
    # get the corresponding label file name
    label_file = os.path.splitext(image_file)[0] + '.txt'
    label_path = os.path.join(labels_path, label_file)
    
    # check if the label file exists and is not empty
    if os.path.exists(label_path) and os.path.getsize(label_path) > 0:
        # read the contents of the label file
        with open(label_path, 'r') as f:
            lines = f.readlines()
        
        # check if all numbers at the beginning of each line are different from 0
        if all(int(line.split()[0]) == 0 for line in lines):
            # move the image file to the OK folder
            os.rename(os.path.join(images_path, image_file), os.path.join(ok_path, image_file))
        else:
            # move the image file to the NOK folder
            os.rename(os.path.join(images_path, image_file), os.path.join(nok_path, image_file))
    else:
        # move the image file to the NOK folder if there is no corresponding label file
        os.rename(os.path.join(images_path, image_file), os.path.join(ok_path, image_file))

print("Done")