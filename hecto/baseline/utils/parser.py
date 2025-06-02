import argparse

def train_parser_arguments():
    """_summary_
    train set parser
    """

    parser = argparse.ArgumentParser(description="✅Train & Val Parser")

    # WANDB SETTING
    parser.add_argument("--wandb", action='store_true')


    # BASE SETTING
    parser.add_argument("--base_path", type=str, default='./')
    parser.add_argument("--data_path", type=str, default="../data")
    parser.add_argument("--save_path", type=str, default="../save")
    parser.add_argument("--train_csv", type=str, default="train.csv")
    parser.add_argument("--test_csv", type=str, default="test.csv")

    parser.add_argument("--seed", type=int, default=42)

    # MODEL SETTING
    parser.add_argument("--deep_classifier", action='store_true')
    parser.add_argument("--centerloss", action='store_true')

    # TRAIN & VAL SETTING
    parser.add_argument("--model", type=str, default='timm/tf_efficientnetv2_s.in21k')
    parser.add_argument("--class_num", type=int, default=396)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--resize", type=int, default=224)
    parser.add_argument("--val_per", type=float, default=0.2)
    parser.add_argument("--transform", type=str, default='BaseTrain')
    parser.add_argument("--val_transform", type=str, default='BaseVal')
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--val_batch_size", type=int, default=128)
    parser.add_argument("--logging_per", type=float, default=0.3)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--criterion", type=str, default="CrossEntropyLoss")
    parser.add_argument("--optimizer", type=str, default="Adam")
    parser.add_argument("--scheduler", type=str, default="StepLR")
    parser.add_argument("--weight_sampler", type=int, default=0)
    parser.add_argument("--cutmix", action='store_true')
    parser.add_argument("--mixup", action='store_true')

    args = parser.parse_args()
    return (args)


def test_parser_arguments():
    """_summary_
    test set parser
    """

    parser = argparse.ArgumentParser(description="✅Test Parser")

    # BASE SETTING
    parser.add_argument("--base_path", type=str, default='./')
    parser.add_argument("--data_path", type=str, default="../data")
    parser.add_argument("--save_path", type=str, default="../save")
    parser.add_argument("--train_csv", type=str, default="train.csv")
    parser.add_argument("--test_csv", type=str, default="test.csv")
    parser.add_argument("--label_encoder_path", type=str, default="le.pkl")
    parser.add_argument("--seed", type=int, default=42)

    # MODEL SETTING
    parser.add_argument("--deep_classifier", action='store_true')
    parser.add_argument("--centerloss", action='store_true')
    
    # TEST SETTING
    parser.add_argument("--model", type=str, default='timm/tf_efficientnetv2_s.in21k')
    parser.add_argument("--model_path", type=str, default="base.pth")
    parser.add_argument("--class_num", type=int, default=396)

    parser.add_argument("--resize", type=int, default=224)
    parser.add_argument("--transform", type=str, default='BaseTest')
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--logging_per", type=float, default=0.3)
    parser.add_argument("--num_workers", type=int, default=2)

    args = parser.parse_args()
    return (args)


def model_soup_parser_arguments():
    """_summary_
    model_soup_parser
    """

    parser = argparse.ArgumentParser(description="✅Model Soup Parser")

     # WANDB SETTING
    parser.add_argument("--wandb", action='store_true')

    parser.add_argument("--model_save_path", type=str, default="save_path")
    parser.add_argument("--label_encoder_path", type=str, default="label.pick")

    # BASE SETTING
    parser.add_argument("--base_path", type=str, default='./')
    parser.add_argument("--data_path", type=str, default="../data")
    parser.add_argument("--save_path", type=str, default="../save")
    parser.add_argument("--train_csv", type=str, default="train.csv")
    parser.add_argument("--test_csv", type=str, default="test.csv")

    parser.add_argument("--seed", type=int, default=42)

    # MODEL SETTING
    parser.add_argument("--deep_classifier", action='store_true')
    parser.add_argument("--centerloss", action='store_true')

    # TRAIN & VAL SETTING
    parser.add_argument("--model", type=str, default='timm/tf_efficientnetv2_s.in21k')
    parser.add_argument("--class_num", type=int, default=396)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--resize", type=int, default=224)
    parser.add_argument("--val_per", type=float, default=0.2)
    parser.add_argument("--transform", type=str, default='BaseTrain')
    parser.add_argument("--val_transform", type=str, default='BaseVal')
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--val_batch_size", type=int, default=128)
    parser.add_argument("--logging_per", type=float, default=0.3)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--criterion", type=str, default="CrossEntropyLoss")
    parser.add_argument("--optimizer", type=str, default="Adam")
    parser.add_argument("--scheduler", type=str, default="StepLR")
    parser.add_argument("--weight_sampler", type=int, default=0)
    parser.add_argument("--cutmix", action='store_true')
    parser.add_argument("--mixup", action='store_true')

    args = parser.parse_args()
    return (args)