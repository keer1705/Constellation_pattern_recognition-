import os 
import shutil
import random


# dataset overall folder
base_dir="dataset"

def splitup_dataset(base_dir,split_ratio=0.2):
    train_dir=os.path.join(base_dir,"train")
    val_dir=os.path.join(base_dir,"val")
    # os.listdir() method is used to get the list of all files and directories in the specified directory.
    for cat in os.listdir(train_dir):
        category_path=os.path.join(train_dir,cat)
        if not os.path.isdir(category_path):
            continue
        # os.makedirs() method is used to create a directory recursively.
        os.makedirs(os.path.join(val_dir,cat),exist_ok=True)

        images=os.listdir(category_path)
        random.shuffle(images)

        val_size=int(len(images)*split_ratio)
        val_images=images[:val_size]

        for img in val_images:
            scr=os.path.join(category_path,img)
            dst=os.path.join(val_dir,cat,img)

            shutil.move(scr,dst)
    print(f"Moved{len(val_images)} images to validation set.")


splitup_dataset(base_dir, split_ratio=0.2)
print("Dataset splitup is completed successfully!!!.....")