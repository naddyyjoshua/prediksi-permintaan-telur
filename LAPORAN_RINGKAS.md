# LAPORAN RINGKAS PROJECT AKHIR KECERDASAN BUATAN

## Judul

**Implementasi Random Forest Regression untuk Prediksi Permintaan Telur Harian pada Peternakan A Berbasis Web**

## 1. Identifikasi Masalah

Peternakan A merupakan peternakan ayam petelur berskala besar dengan jumlah ayam sekitar 65.000 ekor. Berdasarkan kondisi awal yang digunakan dalam project, produksi telur harian berada di sekitar 5.600 butir. Pada hari biasa, sebagian besar telur dapat terjual dan hanya menyisakan stok kecil. Namun, permintaan pasar tidak selalu sama setiap hari. Permintaan dapat meningkat saat akhir pekan, promo distributor, pasar murah, hajatan, Ramadan, Lebaran, Tahun Baru, atau hari besar lainnya.

Kesulitan memperkirakan permintaan dapat menyebabkan dua keadaan. Pertama, stok terlalu sedikit sehingga sebagian permintaan tidak dapat dipenuhi. Kedua, stok terlalu banyak sehingga telur tersisa dan membutuhkan penanganan penyimpanan serta distribusi tambahan. Oleh karena itu, dibuat sistem prediksi permintaan telur harian agar peternak dapat menyiapkan stok dan mengatur distribusi secara lebih terencana.

Pengguna utama sistem adalah pemilik atau pengelola Peternakan A. Pihak yang juga dapat memanfaatkan hasilnya adalah bagian penjualan, gudang, dan distribusi.

## 2. Pemilihan Dataset

Dataset terdiri dari 100 data harian mulai 1 Januari 2026 sampai 10 April 2026. Kolom utama meliputi tanggal, hari, produksi telur, stok awal, stok tersedia, harga telur per kilogram, status event, jenis event, permintaan aktual, jumlah terjual, stok akhir, dan permintaan yang tidak terpenuhi.

Dataset dibuat secara sintetis berdasarkan kondisi yang diberikan, yaitu produksi harian yang stabil di sekitar 5.600 butir serta stok akhir yang umumnya kecil atau habis. Walaupun dapat digunakan untuk demonstrasi project, dataset belum sepenuhnya mewakili kondisi lapangan. Implementasi nyata tetap memerlukan data asli dari pencatatan peternakan.

## 3. Jenis Task Machine Learning

Project menggunakan task **regresi** karena target yang diprediksi berupa nilai numerik, yaitu jumlah permintaan telur harian. Model yang digunakan adalah Random Forest Regressor.

## 4. Eksplorasi dan Preprocessing Data

Tahapan preprocessing meliputi pemeriksaan data kosong, pemeriksaan duplikasi, pengubahan tanggal menjadi format tanggal, konversi kolom numerik, serta penanganan kategori. Fitur bulan dan akhir pekan dibuat dari kolom tanggal. Kolom hari, status event, dan jenis event diubah menggunakan one-hot encoding.

Data dibagi secara kronologis menjadi 80% data training dan 20% data testing. Pembagian kronologis dipilih agar model diuji pada data yang muncul setelah data training.

## 5. Pemilihan dan Pelatihan Model

Model Random Forest Regressor dipilih karena mampu mempelajari hubungan nonlinier antara hari, harga, event, produksi, stok, dan permintaan. Model terdiri dari beberapa decision tree. Prediksi akhir diperoleh dari rata-rata hasil seluruh pohon.

Pipeline model menggabungkan preprocessing dan algoritma regresi. Dengan demikian, data baru yang dimasukkan dari aplikasi web akan diproses menggunakan langkah yang sama seperti data training.

## 6. Evaluasi Model

Evaluasi menggunakan MAE, RMSE, R-Squared, MAPE, dan TimeSeriesSplit cross-validation. MAE menjelaskan rata-rata selisih absolut antara prediksi dan data aktual. RMSE memberikan penalti lebih besar pada kesalahan yang tinggi. R-Squared menunjukkan kemampuan model menjelaskan variasi permintaan. MAPE menunjukkan persentase kesalahan rata-rata.

Accuracy, precision, recall, F1-score, dan confusion matrix tidak digunakan karena project ini merupakan regresi, bukan klasifikasi.

## 7. Implementasi Aplikasi Web

Aplikasi dibuat menggunakan Streamlit. Pengguna memasukkan tanggal, produksi telur, stok awal, harga per kilogram, ada atau tidaknya event, dan jenis event. Sistem akan menampilkan prediksi permintaan, stok tersedia, estimasi jumlah terjual, estimasi stok akhir, dan potensi kekurangan stok.

Aplikasi juga menyediakan dashboard data historis, grafik permintaan dan penjualan, dataset, metrik evaluasi, hasil prediksi data uji, dan feature importance.

## Kesimpulan

Project berhasil membangun alur machine learning lengkap mulai dari dataset, preprocessing, training, evaluasi, penyimpanan model, hingga aplikasi web. Sistem dapat digunakan sebagai demonstrasi prediksi permintaan telur harian pada Peternakan A. Meskipun demikian, hasil model masih bergantung pada data simulasi sehingga belum dapat langsung digunakan sebagai dasar keputusan operasional nyata.

## Rekomendasi

Pengembangan berikutnya perlu menggunakan data lapangan minimal beberapa bulan sampai satu tahun. Variabel tambahan yang dapat dipertimbangkan adalah jumlah pelanggan, pesanan distributor, promosi, hari gajian, cuaca distribusi, dan riwayat permintaan mingguan. Model juga dapat dibandingkan dengan Linear Regression, Gradient Boosting, atau XGBoost, serta dikembangkan menjadi aplikasi mobile.
