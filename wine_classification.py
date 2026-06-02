from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# 데이터셋 로드
wine = load_wine()

X = wine.data
y = wine.target

# train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# 모델 생성
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# 모델 학습
model.fit(X_train, y_train)

# 예측
y_pred = model.predict(X_test)

# 정확도 계산
accuracy = accuracy_score(y_test, y_pred)

print("===== Wine Classification =====")
print("Dataset Shape:", X.shape)
print("Classes:", wine.target_names)
print("Accuracy:", accuracy)

print("Number of Samples:", len(X))