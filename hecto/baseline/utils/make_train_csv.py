import pandas as pd
import os
import cv2

def make_train_csv(path:str):
    folders = os.listdir(os.path.join(path, 'train'))
    dicts = {}
    for f in folders:
        f_imgs = os.listdir(os.path.join(path, 'train', f))
        for img in f_imgs:
            keys = os.path.join("train", f, img)
            dicts[keys] = f

    df = pd.DataFrame(list(dicts.items()), columns=['img_path', 'label'])

    df['img_path'] = df['img_path'].str.replace("\\", "/")
    df.to_csv(os.path.join(path, 'train.csv'), index=False)
    return (df)

