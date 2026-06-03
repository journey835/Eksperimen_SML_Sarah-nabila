import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder

def clean_and_preprocess_data(file_path, output_dir):
    print("Mulai proses otomatisasi preprocessing...")
    
    # Load Data
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset tidak ditemukan di: {file_path}")
    df = pd.read_csv(file_path)
    
    # Deteksi & Penanganan Outlier
    kolom_numerik_raw = df.select_dtypes(include=[np.number]).drop(columns=['CustomerID', 'Conversion']).columns
    Q1 = df[kolom_numerik_raw].quantile(0.25)
    Q3 = df[kolom_numerik_raw].quantile(0.75)
    IQR = Q3 - Q1
    df_cleaned = df[~((df[kolom_numerik_raw] < (Q1 - 1.5 * IQR)) | (df[kolom_numerik_raw] > (Q3 + 1.5 * IQR))).any(axis=1)]
    
    # Pemisahan Fitur dan Target
    X = df_cleaned.drop(columns=['CustomerID', 'AdvertisingPlatform', 'AdvertisingTool', 'Conversion'])
    y = df_cleaned['Conversion']
    
    # Split Data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    kolom_kategori = ['Gender', 'CampaignChannel', 'CampaignType']
    kolom_numerik = X.drop(columns=kolom_kategori).columns
    
    # Transformasi Data Latih 
    encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
    scaler = StandardScaler()
    
    X_train_cat = encoder.fit_transform(X_train[kolom_kategori])
    X_train_num = scaler.fit_transform(X_train[kolom_numerik])
    nama_kolom_baru = encoder.get_feature_names_out(kolom_kategori)
    
    X_train_ready = pd.concat([
        pd.DataFrame(X_train_num, columns=kolom_numerik, index=X_train.index),
        pd.DataFrame(X_train_cat, columns=nama_kolom_baru, index=X_train.index)
    ], axis=1)
    
    # Transformasi Data Uji 
    X_test_cat = encoder.transform(X_test[kolom_kategori])
    X_test_num = scaler.transform(X_test[kolom_numerik])
    
    X_test_ready = pd.concat([
        pd.DataFrame(X_test_num, columns=kolom_numerik, index=X_test.index),
        pd.DataFrame(X_test_cat, columns=nama_kolom_baru, index=X_test.index)
    ], axis=1)
    
    os.makedirs(output_dir, exist_ok=True)
    X_train_ready.to_csv(os.path.join(output_dir, "X_train_ready.csv"), index=False)
    X_test_ready.to_csv(os.path.join(output_dir, "X_test_ready.csv"), index=False)
    y_train.to_csv(os.path.join(output_dir, "y_train.csv"), index=False)
    y_test.to_csv(os.path.join(output_dir, "y_test.csv"), index=False)
    
    print("=======================================")
    print(f"Hasil export sukses disimpan di: {output_dir}")
    print("Otomatisasi Preprocessing Selesai 100%!")
    print("=======================================")

if __name__ == "__main__":
    clean_and_preprocess_data(
        file_path="dataset_raw/digital_marketing_campaign_dataset.csv",
        output_dir="preprocessing/digital_marketing_campaign_dataset_preprocessing"
    )

