import csv                        
import math                       
import random                     
from collections import Counter   
from pathlib import Path          

# =====================================================================
# 1. PENGATURAN (PARAMETER)
# =====================================================================
FILE_DATA = Path(__file__).with_name("heart_disease_uci.csv")  # lokasi dataset
SEED = 42              # agar hasil acak selalu sama setiap dijalankan
RASIO_UJI = 0.2        # 20% data uji, 80% data latih
JUMLAH_FOLD = 5        # jumlah fold pada cross validation
MIN_SPLIT = 10         # minimal data dalam node agar boleh dipecah

# Kandidat parameter yang dicoba saat tuning
KANDIDAT_DEPTH = [2, 3, 4, 5, 6, 8]     # kedalaman maksimum pohon
KANDIDAT_LEAF = [1, 5, 10, 20]          # minimal data pada setiap daun

# Fitur klinis yang dipakai.
# 'id' dibuang (hanya nomor urut), 'dataset' dibuang (asal rumah sakit, bukan faktor klinis),
# 'ca' dan 'thal' dibuang karena lebih dari 50% nilainya kosong.
FITUR_NUMERIK = ["age", "trestbps", "chol", "thalch", "oldpeak"]
FITUR_KATEGORI = ["sex", "cp", "fbs", "restecg", "exang", "slope"]
FITUR = FITUR_NUMERIK + FITUR_KATEGORI
NAMA_KELAS = {0: "Tidak Berisiko", 1: "Berisiko"}


# =====================================================================
# 2. MEMUAT DAN MEMBERSIHKAN DATA
# =====================================================================
def muat_data(path):
    """Membaca CSV, mengubah tipe data, menandai nilai kosong, dan membuang duplikat."""
    data, sudah_ada, duplikat = [], set(), 0
    with open(path, newline="", encoding="utf-8") as berkas:
        for baris in csv.DictReader(berkas):                 # setiap baris = satu pasien
            # Duplikat dicek pada semua kolom kecuali id
            kunci = tuple(v for k, v in baris.items() if k != "id")
            if kunci in sudah_ada:
                duplikat += 1
                continue
            sudah_ada.add(kunci)

            pasien = {}
            for f in FITUR_NUMERIK:                          # ubah teks menjadi angka
                nilai = float(baris[f]) if baris[f] != "" else None
                # Kolesterol / tekanan darah 0 tidak mungkin secara medis -> dianggap kosong
                if f in ("chol", "trestbps") and nilai == 0:
                    nilai = None
                pasien[f] = nilai
            for f in FITUR_KATEGORI:                         # kategori tetap berupa teks
                pasien[f] = baris[f] if baris[f] != "" else None
            # Target: num 0 = tidak sakit, num 1-4 = sakit (dijadikan 1)
            pasien["target"] = 1 if int(baris["num"]) > 0 else 0
            data.append(pasien)
    return data, duplikat


# =====================================================================
# 3. PREPROCESSING
# =====================================================================
def median(nilai):
    """Menghitung median dari daftar angka."""
    urut = sorted(nilai)
    tengah = len(urut) // 2
    if len(urut) % 2 == 1:                                   # jumlah data ganjil
        return urut[tengah]
    return (urut[tengah - 1] + urut[tengah]) / 2             # jumlah data genap


def hitung_nilai_pengisi(data_latih):
    """Median (numerik) dan modus (kategori), dihitung HANYA dari data latih."""
    pengisi = {}
    for f in FITUR_NUMERIK:
        pengisi[f] = median([p[f] for p in data_latih if p[f] is not None])
    for f in FITUR_KATEGORI:
        frekuensi = Counter(p[f] for p in data_latih if p[f] is not None)
        pengisi[f] = frekuensi.most_common(1)[0][0]          # nilai paling sering
    return pengisi


def isi_kosong(data, pengisi):
    """Mengembalikan salinan data yang nilai kosongnya sudah diisi."""
    hasil = []
    for p in data:
        baru = dict(p)                                       # data asli tidak diubah
        for f in FITUR:
            if baru[f] is None:
                baru[f] = pengisi[f]
        hasil.append(baru)
    return hasil


def bagi_stratified(data, rasio_uji, seed):
    """Membagi data latih/uji dengan proporsi kelas yang tetap seimbang."""
    acak = random.Random(seed)
    latih, uji = [], []
    for kelas in (0, 1):                                     # proses tiap kelas terpisah
        kelompok = [p for p in data if p["target"] == kelas]
        acak.shuffle(kelompok)
        batas = round(len(kelompok) * rasio_uji)
        uji += kelompok[:batas]
        latih += kelompok[batas:]
    acak.shuffle(latih)
    acak.shuffle(uji)
    return latih, uji


# =====================================================================
# 4. ALGORITMA DECISION TREE
# =====================================================================
def entropy(data):
    """Entropy = -jumlah(p * log2 p). Semakin kecil, semakin murni datanya."""
    total = len(data)
    jumlah_sakit = sum(p["target"] for p in data)
    hasil = 0.0
    for jumlah in (jumlah_sakit, total - jumlah_sakit):
        if jumlah > 0:                                       # log2(0) tidak terdefinisi
            peluang = jumlah / total
            hasil -= peluang * math.log2(peluang)
    return hasil


def ke_kiri(pasien, fitur, batas):
    """Aturan percabangan: numerik memakai <=, kategori memakai ==."""
    if fitur in FITUR_NUMERIK:
        return pasien[fitur] <= batas
    return pasien[fitur] == batas


def kandidat_batas(data, fitur):
    """Daftar titik pemecahan yang akan diuji pada sebuah fitur."""
    unik = sorted(set(p[fitur] for p in data))
    if fitur in FITUR_NUMERIK:                               # titik tengah dua nilai berurutan
        return [(a + b) / 2 for a, b in zip(unik, unik[1:])]
    return unik if len(unik) > 1 else []                     # setiap kategori


def cari_split_terbaik(data, min_leaf):
    """Mencari fitur dan batas dengan Information Gain tertinggi."""
    entropy_induk = entropy(data)
    terbaik = None
    gain_terbaik = 0.0
    for fitur in FITUR:
        for batas in kandidat_batas(data, fitur):
            kiri = [p for p in data if ke_kiri(p, fitur, batas)]
            kanan = [p for p in data if not ke_kiri(p, fitur, batas)]
            if len(kiri) < min_leaf or len(kanan) < min_leaf:
                continue                                     # anak terlalu kecil
            # Entropy anak dibobot sesuai jumlah datanya
            entropy_anak = (len(kiri) * entropy(kiri) + len(kanan) * entropy(kanan)) / len(data)
            gain = entropy_induk - entropy_anak              # Information Gain
            if gain > gain_terbaik:
                gain_terbaik = gain
                terbaik = (fitur, batas, gain, kiri, kanan)
    return terbaik


def bangun_pohon(data, max_depth, min_leaf, depth=0):
    """Membangun pohon secara rekursif."""
    jumlah_sakit = sum(p["target"] for p in data)
    node = {
        "jumlah": len(data),                                 # banyak data pada node
        "peluang": jumlah_sakit / len(data),                 # proporsi pasien sakit
        "kelas": 1 if jumlah_sakit * 2 >= len(data) else 0,  # kelas mayoritas
    }
    # Kondisi berhenti: terlalu dalam, data sedikit, atau sudah murni
    if depth >= max_depth or len(data) < MIN_SPLIT or jumlah_sakit in (0, len(data)):
        return node
    split = cari_split_terbaik(data, min_leaf)
    if split is None:                                        # tidak ada pemecahan yang berguna
        return node
    fitur, batas, gain, kiri, kanan = split
    node.update({
        "fitur": fitur,
        "batas": batas,
        "gain": gain,
        "kiri": bangun_pohon(kiri, max_depth, min_leaf, depth + 1),
        "kanan": bangun_pohon(kanan, max_depth, min_leaf, depth + 1),
    })
    return node


def prediksi(node, pasien):
    """Menelusuri pohon sampai daun, lalu mengembalikan daun tersebut."""
    while "fitur" in node:
        arah = "kiri" if ke_kiri(pasien, node["fitur"], node["batas"]) else "kanan"
        node = node[arah]
    return node


# =====================================================================
# 5. EVALUASI MODEL
# =====================================================================
def evaluasi(pohon, data):
    """Menghitung confusion matrix dan metrik evaluasi."""
    tp = tn = fp = fn = 0
    for p in data:
        tebakan = prediksi(pohon, p)["kelas"]
        if tebakan == 1 and p["target"] == 1:
            tp += 1                                          # sakit, ditebak sakit
        elif tebakan == 0 and p["target"] == 0:
            tn += 1                                          # sehat, ditebak sehat
        elif tebakan == 1:
            fp += 1                                          # sehat, ditebak sakit
        else:
            fn += 1                                          # sakit, ditebak sehat
    presisi = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "akurasi": (tp + tn) / len(data),
        "presisi": presisi,
        "recall": recall,
        "spesifisitas": tn / (tn + fp) if tn + fp else 0.0,
        "f1": 2 * presisi * recall / (presisi + recall) if presisi + recall else 0.0,
    }


def cross_validation(data_latih, max_depth, min_leaf):
    """Rata-rata F1 dan akurasi dari K-Fold pada data latih."""
    total_f1 = total_akurasi = 0.0
    for i in range(JUMLAH_FOLD):
        validasi = data_latih[i::JUMLAH_FOLD]                # fold ke-i untuk validasi
        latih = [p for j, p in enumerate(data_latih) if j % JUMLAH_FOLD != i]
        pengisi = hitung_nilai_pengisi(latih)                # mencegah kebocoran data
        pohon = bangun_pohon(isi_kosong(latih, pengisi), max_depth, min_leaf)
        skor = evaluasi(pohon, isi_kosong(validasi, pengisi))
        total_f1 += skor["f1"]
        total_akurasi += skor["akurasi"]
    return total_f1 / JUMLAH_FOLD, total_akurasi / JUMLAH_FOLD


# =====================================================================
# 6. MENAMPILKAN HASIL
# =====================================================================
def cetak_judul(teks):
    print("\n" + "=" * 64 + f"\n{teks}\n" + "=" * 64)


def cetak_pohon(node, indent=""):
    """Mencetak pohon keputusan dalam bentuk teks."""
    if "fitur" not in node:                                  # node daun
        print(f"{indent}-> {NAMA_KELAS[node['kelas']]} "
              f"(data={node['jumlah']}, peluang sakit={node['peluang']:.0%})")
        return
    fitur, batas = node["fitur"], node["batas"]
    numerik = fitur in FITUR_NUMERIK
    teks = f"{batas:g}" if numerik else batas
    print(f"{indent}JIKA {fitur} {'<=' if numerik else '=='} {teks}:")
    cetak_pohon(node["kiri"], indent + "|   ")
    print(f"{indent}SELAIN ITU ({fitur} {'>' if numerik else '!='} {teks}):")
    cetak_pohon(node["kanan"], indent + "|   ")


def hitung_kepentingan(node, hasil):
    """Kepentingan fitur = total (gain x jumlah data) dari semua percabangannya."""
    if "fitur" in node:
        hasil[node["fitur"]] += node["gain"] * node["jumlah"]
        hitung_kepentingan(node["kiri"], hasil)
        hitung_kepentingan(node["kanan"], hasil)
    return hasil


def cetak_evaluasi(nama, skor):
    print(f"\n[{nama}]")
    for metrik in ("akurasi", "presisi", "recall", "spesifisitas", "f1"):
        print(f"  {metrik.capitalize():13s}: {skor[metrik]:.2%}")
    print("  Confusion Matrix      Prediksi 0   Prediksi 1")
    print(f"    Aktual 0           {skor['tn']:8d}   {skor['fp']:10d}")
    print(f"    Aktual 1           {skor['fn']:8d}   {skor['tp']:10d}")


# =====================================================================
# 7. PROGRAM UTAMA
# =====================================================================
def main():
    cetak_judul("1. MEMUAT DATA")
    data, duplikat = muat_data(FILE_DATA)
    sakit = sum(p["target"] for p in data)
    print(f"Jumlah data       : {len(data)} (duplikat dibuang: {duplikat})")
    print(f"Kelas             : Tidak Berisiko={len(data) - sakit}, Berisiko={sakit}")
    print("Nilai kosong per fitur:")
    for f in FITUR:
        kosong = sum(p[f] is None for p in data)
        print(f"  {f:10s}: {kosong:4d} ({kosong / len(data):.1%})")

    cetak_judul("2. PREPROCESSING")
    latih, uji = bagi_stratified(data, RASIO_UJI, SEED)
    pengisi = hitung_nilai_pengisi(latih)
    latih_bersih = isi_kosong(latih, pengisi)
    uji_bersih = isi_kosong(uji, pengisi)
    print(f"Data latih        : {len(latih)}")
    print(f"Data uji          : {len(uji)}")
    print("Nilai pengisi     :", pengisi)

    cetak_judul(f"3. TUNING PARAMETER ({JUMLAH_FOLD}-FOLD CROSS VALIDATION)")
    print("max_depth  min_leaf   F1       Akurasi")
    terbaik = None
    for depth in KANDIDAT_DEPTH:
        for leaf in KANDIDAT_LEAF:
            f1, akurasi = cross_validation(latih, depth, leaf)
            print(f"{depth:9d}  {leaf:8d}   {f1:.2%}   {akurasi:.2%}")
            if terbaik is None or f1 > terbaik[0]:           # simpan F1 tertinggi
                terbaik = (f1, depth, leaf)
    _, depth, leaf = terbaik
    print(f"\nParameter terbaik : max_depth={depth}, min_leaf={leaf}")

    cetak_judul("4. POHON KEPUTUSAN")
    pohon = bangun_pohon(latih_bersih, depth, leaf)          # model akhir
    cetak_pohon(pohon)

    cetak_judul("5. EVALUASI MODEL")
    cetak_evaluasi("Data Latih", evaluasi(pohon, latih_bersih))
    cetak_evaluasi("Data Uji", evaluasi(pohon, uji_bersih))
    mayoritas = Counter(p["target"] for p in latih).most_common(1)[0][0]
    dasar = sum(p["target"] == mayoritas for p in uji) / len(uji)
    print(f"\nPembanding (selalu menebak kelas mayoritas): akurasi {dasar:.2%}")

    cetak_judul("6. TINGKAT KEPENTINGAN FITUR")
    penting = hitung_kepentingan(pohon, Counter())
    total = sum(penting.values())
    for fitur, nilai in penting.most_common():
        print(f"  {fitur:10s}: {nilai / total:.1%}")

    cetak_judul("7. CONTOH PREDIKSI PASIEN BARU")
    pasien_baru = {                                          # silakan ubah nilainya
        "age": 58, "sex": "Male", "cp": "asymptomatic", "trestbps": 145,
        "chol": 260, "fbs": "FALSE", "restecg": "normal", "thalch": 120,
        "exang": "TRUE", "oldpeak": 2.0, "slope": "flat",
    }
    daun = prediksi(pohon, pasien_baru)
    for nama, nilai in pasien_baru.items():
        print(f"  {nama:10s}: {nilai}")
    print(f"Hasil             : {NAMA_KELAS[daun['kelas']]} "
          f"(peluang sakit pada daun: {daun['peluang']:.0%})")


if __name__ == "__main__":
    main()