from utils import test_parser_arguments
from configs import TestConfig
from datasets import TestDataset
from models import BaseModel

import pandas as pd
import os
import pickle
import torch
import torch.nn.functional as F
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader
from tqdm import tqdm


def test():

    # parser setting
    args = test_parser_arguments()

    # test config setting
    config = TestConfig(
        base_path=args.base_path,
        data_path=args.data_path,
        save_path=args.save_path,
        train_csv=args.train_csv,
        test_csv=args.test_csv,
        label_encoder_path=args.label_encoder_path,
        seed=args.seed,
        model=args.model,
        model_path=args.model_path,
        class_num=args.class_num,
        centerloss=args.centerloss,
        deep_classifier=args.deep_classifier,
        resize=args.resize,
        transform=args.transform,
        batch_size=args.batch_size,
        logging_per=args.logging_per,
        num_workers=args.num_workers,
    )
    config.print_config()

    test_df = pd.read_csv(config.test_csv)
    sample_submission = pd.read_csv(os.path.join(config.data_path, 'sample_submission.csv'))

    # load label encoding
    with open(os.path.join(config.label_encoder_path), "rb") as f:
        le = pickle.load(f)
    label_to_index = {label: idx for idx, label in enumerate(le.classes_)}
    #sample submission 에서 label에 해당하는 index dict 가져오기
    labels_index_dict =  {col:i-1 for i,col in enumerate(sample_submission.columns) if col != 'ID'}
    assert label_to_index == labels_index_dict, "Label Encoder and Sample Submission index is not equal !!! -> 아직 구현 못했음"

    labels_cols = [col for col in sample_submission.columns if col != 'ID']


    testdataset = TestDataset(config, test_df)
    testdataloader = DataLoader(testdataset, batch_size=config.batch_size, shuffle=False)

    model = BaseModel(config, pretrain=False).to(config.device)
    model.load_state_dict(torch.load(config.model_path))

    results = []
    model.eval()
    with torch.no_grad():
        for batch in tqdm(testdataloader):
            imgs = batch['image'].to(config.device)

            out = model(imgs)
            probs = F.softmax(out, dim=1)
            results.extend(probs.cpu().numpy())

    sample_submission[labels_cols] = pd.DataFrame(results, columns=labels_cols)
    print(sample_submission)
    sample_submission.to_csv(os.path.join(config.save_path, "result.csv"), index=False)

if __name__ == '__main__':
    test()