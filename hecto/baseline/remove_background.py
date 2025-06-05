from rembg import remove
from tqdm import tqdm
from PIL import Image
import pandas as pd
import os
import io

def remove_background(train_csv):
    train_df = pd.read_csv(train_csv)
    rembg_data = []

    for idx, row in tqdm(train_df.iterrows(), total=len(train_df)):
        img_path = row['img_path']
        label = row['label']

        # 이미지 열기 (PIL)
        try:
            with Image.open(img_path) as img:
                img = img.convert("RGB")  # rembg는 RGB를 기대함
        except Exception as e:
            print(f"[Error] 이미지 로드 실패: {img_path}, 이유: {e}")
            continue

        # rembg로 배경 제거
        with io.BytesIO() as input_buffer:
            img.save(input_buffer, format="PNG")
            input_bytes = input_buffer.getvalue()

        output_bytes = remove(input_bytes)

        # output을 이미지로 다시 열기
        output_image = Image.open(io.BytesIO(output_bytes))

        # 저장 경로 설정
        new_path = os.path.join("rembg_train", *img_path.split("/")[1:-1])
        os.makedirs(new_path, exist_ok=True)

        save_name = os.path.join(new_path, os.path.splitext(os.path.basename(img_path))[0] + "_rembg.png")
        output_image.save(save_name)

        # 경로 저장
        rembg_data.append({
            'img_path': save_name.replace("\\", "/"),
            'label': label
        })

    # 결과 저장
    train_rembg_df = pd.DataFrame(rembg_data)
    train_rembg_df.to_csv("train_rembg.csv", index=False)
