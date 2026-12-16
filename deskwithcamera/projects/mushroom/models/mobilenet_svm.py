"""Model 4: MobileNetV2 embedding + Linear SVM (the combination chosen after the comparison of 6 combinations).

Same 1280 numbers per card as model 2 (the network is NOT retrained); only the small classifier is different:
a linear SVM on standardised features instead of logistic regression.
"""
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from projects.mushroom.models.mobilenet_lr import MobileNetLogReg


class MobileNetSvm(MobileNetLogReg):
    id, key = 4, "mobilenet_svm"
    name = "MobileNetV2 embedding + Linear SVM"
    description = "Shapes + colors, 1280 features. Needs PyTorch and pretrained weights."

    def make_classifier(self):
        return make_pipeline(StandardScaler(), LinearSVC(C=1.0, max_iter=20000))
