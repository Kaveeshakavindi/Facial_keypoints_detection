from Model import model
import tensorflow as tf
import pandas as pd
from DataPreprocessing import drop_naan_values, preprocess_x_data, preprocess_y_data
import matplotlib.pyplot as plt

look_up = pd.read_csv('Data/IdLookupTable.csv')
train_data = pd.read_csv('Data/training.csv')
test_data = pd.read_csv('Data/test.csv')
feature_names = [
    "left_eye_center_x", "left_eye_center_y",
    "right_eye_center_x", "right_eye_center_y",
    "left_eye_inner_corner_x", "left_eye_inner_corner_y",
    "left_eye_outer_corner_x", "left_eye_outer_corner_y",
    "right_eye_inner_corner_x", "right_eye_inner_corner_y",
    "right_eye_outer_corner_x", "right_eye_outer_corner_y",
    "left_eyebrow_inner_end_x", "left_eyebrow_inner_end_y",
    "left_eyebrow_outer_end_x", "left_eyebrow_outer_end_y",
    "right_eyebrow_inner_end_x", "right_eyebrow_inner_end_y",
    "right_eyebrow_outer_end_x", "right_eyebrow_outer_end_y",
    "nose_tip_x", "nose_tip_y",
    "mouth_left_corner_x", "mouth_left_corner_y",
    "mouth_right_corner_x", "mouth_right_corner_y",
    "mouth_center_top_lip_x", "mouth_center_top_lip_y",
    "mouth_center_bottom_lip_x", "mouth_center_bottom_lip_y"
]

# preprocess data (train)
train_data_clean = drop_naan_values(data=train_data)
X = preprocess_x_data(data=train_data_clean)
y = preprocess_y_data(data=train_data_clean)

# preprocess data (test)
X_test = preprocess_x_data(data=test_data)


# train model
history = model.fit(
    X,
    y,
    validation_split=0.2,
    epochs=20,
    batch_size=32
)

# test model (kaggle submission)
pred_lookup = {}
predictions = model.predict(X_test) * 96
for img_idx in range(len(X_test)):
    for feat_idx, feat_name in enumerate(feature_names):
        pred_lookup[(img_idx + 1, feat_name)] = predictions[img_idx][feat_idx]

look_up['Location'] = look_up.apply(
    lambda row: pred_lookup[(row['ImageId'], row['FeatureName'])], axis=1
)

output = look_up[['RowId', 'Location']]
output.to_csv('submission_3.csv', index=False)
print(output.shape)  # should be (27124, 2)
print(output.head())

# plot model performance
plt.plot(history.history["loss"], label="Train")
plt.plot(history.history["val_loss"], label="Validation")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.legend()
plt.show()