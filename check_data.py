
import pandas as pd

files = [
    "ANN_X_train_trans.csv",
    "ANN_X_test_trans.csv",
    "ANN_y_train.csv",
    "ANN_y_test.csv"
]

for file in files:
    df = pd.read_csv(file)

    print("\n" + "=" * 50)
    print("FILE:", file)
    print("SHAPE:", df.shape)
    print("COLUMNS:", df.columns.tolist())
    print("\nFIRST 2 ROWS:")
    print(df.head(2))

    if file.startswith("ANN_X"):
        print("\nMINIMUM VALUES:")
        print(df.min())

        print("\nMAXIMUM VALUES:")
        print(df.max())
