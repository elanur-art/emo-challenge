import os
import numpy as np
import pandas as pd
import librosa
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings("ignore")

# ============================================================
# kendi bilgisayarınızdaki dosya yoluna göre düzenleyin
# ============================================================
DATASET_KLASORU = r"C:\Users\elanu\OneDrive\Desktop\Datasett"
METADATA_DOSYASI = os.path.join(DATASET_KLASORU, "master_metadata.xlsx")

# RMS (Enerji) ve ZCR (Tizlik) eşikleri
RMS_YUKSEK_ESIK = 0.05  # Bu değerden büyüğü Mutlu/Ofkeli/Saskin
RMS_DUSUK_ESIK = 0.010  # Bu değerden küçüğü Uzgun
ZCR_SASKIN_SINIR = 0.13  # Yüksek tizlik
ZCR_OFKELI_SINIR = 0.08  # Orta-yüksek tizlik


def faz1_kural_tabanli_tahmin(wav_path):
    try:
        y, sr = librosa.load(wav_path, sr=22050)
        y, _ = librosa.effects.trim(y)

        rms = np.mean(librosa.feature.rms(y=y))
        zcr = np.mean(librosa.feature.zero_crossing_rate(y))

        # ---  DUYGU KARAR MANTIĞI ---
        if rms > RMS_YUKSEK_ESIK:
            if zcr > ZCR_SASKIN_SINIR:
                return "saskin"
            elif zcr > ZCR_OFKELI_SINIR:
                return "ofkeli"
            else:
                return "mutlu"
        elif rms < RMS_DUSUK_ESIK:
            return "uzgun"
        else:
            return "notr"
    except:
        return None


def main():
    print("🚀 Faz 1: 5 Temel Duygu Üzerinden Tüm Dosyalar Test Ediliyor...")

    if not os.path.exists(METADATA_DOSYASI):
        print("❌ Metadata dosyası bulunamadı!")
        return

    df_meta = pd.read_excel(METADATA_DOSYASI, sheet_name="Kullanılabilir")
    toplam_kayit_excel = len(df_meta)  # Excel'deki tüm kayıtlar

    duygu_esitleme = {
        "mutlu": "mutlu", "happy": "mutlu",
        "ofkeli": "ofkeli", "furious": "ofkeli", "angry": "ofkeli",
        "notr": "notr", "neutral": "notr",
        "uzgun": "uzgun", "sad": "uzgun",
        "saskin": "saskin", "shocked": "saskin", "surprised": "saskin", "sasquin": "saskin", "şaşkin": "saskin"
    }

    y_true = []
    y_pred = []

    for idx, row in df_meta.iterrows():
        label = str(row['Duygu']).strip().lower()
        tr_map = str.maketrans("şçğüöı", "scguoi")
        clean_label = duygu_esitleme.get(label.translate(tr_map))

        if clean_label:
            tahmin = faz1_kural_tabanli_tahmin(row['Dosya_Yolu'])
            if tahmin:
                y_true.append(clean_label)
                y_pred.append(tahmin)

    # --- HESAPLAMALAR ---
    accuracy = accuracy_score(y_true, y_pred)
    labels = sorted(list(set(y_true)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    islenen_sayisi = len(y_true)
    dogru_tahmin = np.sum(np.diag(cm))
    yanlis_tahmin = islenen_sayisi - dogru_tahmin

    # --- TERMİNAL ÇIKTISI (GENEL ÖZET) ---
    print("\n" + "=" * 60)
    print(f"{'📊 FAZ 1 ANALİZ SONUÇLARI':^60}")
    print("=" * 60)
    print(f"📁 Toplam Kayıt (Excel):         {toplam_kayit_excel}")
    print(f"✅ Kullanılabilir Kayıt:         {islenen_sayisi}")
    print(f"✔️  Doğru Tahmin Sayısı:         {dogru_tahmin}")
    print(f"❌ Yanlış Tahmin Sayısı:         {yanlis_tahmin}")
    print(f"🎯 Genel Doğruluk (Accuracy):    %{accuracy * 100:.2f}")
    print("-" * 60)

    # --- TERMİNAL ÇIKTISI (DUYGU BAZLI TABLO) ---
    print(f"\n{'📈 DUYGU BAZLI AYRINTILI RAPOR':^60}")
    header = f"{'Duygu':<12} | {'Toplam':<8} | {'Doğru':<8} | {'Yanlış':<8} | {'Başarı %':<10}"
    print(header)
    print("-" * len(header))

    for i, duygu in enumerate(labels):
        d_toplam = np.sum(cm[i, :])
        d_dogru = cm[i, i]
        d_yanlis = d_toplam - d_dogru
        d_acc = (d_dogru / d_toplam) * 100 if d_toplam > 0 else 0

        print(f"{duygu.capitalize():<12} | {d_toplam:<8} | {d_dogru:<8} | {d_yanlis:<8} | %{d_acc:.2f}")

    print("=" * len(header))

    # --- GÖRSELLEŞTİRME ---
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Reds',
                xticklabels=labels, yticklabels=labels)
    plt.title(f"Faz 1: Kural Tabanlı Tahmin Matrisi\nGenel Doğruluk: %{accuracy * 100:.2f}")
    plt.xlabel("Kuralın Tahmini")
    plt.ylabel("Gerçek Duygu")
    plt.show()


if __name__ == "__main__":
    main()