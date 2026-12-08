import numpy as np


def get_metrics(prediction, target):
    """Compute Dice and IoU between binary prediction and target masks."""
    intersection = np.logical_and(prediction, target).sum()
    union = np.logical_or(prediction, target).sum()

    dice = 2.0 * intersection / (prediction.sum() + target.sum() + 1e-6)
    iou = intersection / (union + 1e-6)
    return float(dice), float(iou)


def get_mean(save_metrics):
    """Aggregate per-sample metrics into dataset-level statistics."""
    mean_metrics = {}
    classes_list = []
    all_class_dice = []
    all_class_iou = []
    all_dice = []
    all_iou = []

    for each_item in save_metrics.values():
        if "exp" not in each_item:
            continue
        class_name = each_item["exp"]
        if class_name not in classes_list:
            classes_list.append(class_name)

    for per_class_name in classes_list:
        dice_per_class_list = []
        iou_per_class_list = []

        for each_item in save_metrics.values():
            if each_item.get("exp") != per_class_name:
                continue
            dice_per_class_list.append(each_item["dice"])
            iou_per_class_list.append(each_item["IoU"])
            all_dice.append(each_item["dice"])
            all_iou.append(each_item["IoU"])

        mean_metrics[per_class_name] = {
            "dice": sum(dice_per_class_list) / (len(dice_per_class_list) + 1e-6),
            "IoU": sum(iou_per_class_list) / (len(iou_per_class_list) + 1e-6),
        }
        all_class_dice.append(mean_metrics[per_class_name]["dice"])
        all_class_iou.append(mean_metrics[per_class_name]["IoU"])

    mean_metrics["mean_class_dice"] = sum(all_class_dice) / (len(all_class_dice) + 1e-6)
    mean_metrics["mean_class_iou"] = sum(all_class_iou) / (len(all_class_iou) + 1e-6)
    mean_metrics["mean_dice"] = sum(all_dice) / (len(all_dice) + 1e-6)
    mean_metrics["mean_iou"] = sum(all_iou) / (len(all_iou) + 1e-6)
    return mean_metrics
