import os
import pandas as pd


def make_submission_file(pred_df, sample_dir, submission_dir, file_name):
    sample_submission = pd.read_csv(
        os.path.join(sample_dir, 'sample_submission.csv'),
        encoding='utf-8-sig',
    )

    cls_columns = sample_submission.columns[1:]
    pred_df = pred_df[cls_columns]

    sample_submission[cls_columns] = pred_df.values

    if not os.path.isdir(submission_dir):
        os.mkdir(submission_dir)

    sample_submission.to_csv(
        os.path.join(submission_dir, file_name),
        index=False, encoding='utf-8-sig'
    )