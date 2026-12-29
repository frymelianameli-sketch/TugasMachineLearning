import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Klasifikasi Jamur Beracun", page_icon="🍄")
st.title("🍄 Klasifikasi Jamur Beracun")
st.caption("Mini Project Machine Learning · Fry imeliana zinta  · 202343500203 · Unindra")



ARTI = {
 "cap-shape": {"b":"lonceng","c":"kerucut","x":"cembung","f":"datar","k":"berbenjol","s":"cekung"},
 "cap-surface": {"f":"berserat","g":"beralur","y":"bersisik","s":"halus"},
 "cap-color": {"n":"cokelat","b":"krem","c":"kayu manis","g":"abu-abu","r":"hijau","p":"merah muda","u":"ungu","e":"merah","w":"putih","y":"kuning"},
 "bruises": {"t":"ada memar","f":"tidak ada memar"},
 "odor": {"a":"almond","l":"adas manis","c":"kreosot","y":"amis","f":"busuk","m":"apek","n":"tidak berbau","p":"menyengat","s":"pedas"},
 "gill-attachment": {"a":"menempel","d":"menurun","f":"bebas","n":"berlekuk"},
 "gill-spacing": {"c":"rapat","w":"padat","d":"jarang"},
 "gill-size": {"b":"lebar","n":"sempit"},
 "gill-color": {"k":"hitam","n":"cokelat","b":"krem","h":"cokelat tua","g":"abu-abu","r":"hijau","o":"oranye","p":"merah muda","u":"ungu","e":"merah","w":"putih","y":"kuning"},
 "stalk-shape": {"e":"membesar","t":"meruncing"},
 "stalk-root": {"b":"umbi","c":"gada","u":"cawan","e":"sama","z":"rizomorf","r":"berakar","?":"tidak diketahui"},
 "stalk-surface-above-ring": {"f":"berserat","y":"bersisik","k":"seperti sutra","s":"halus"},
 "stalk-surface-below-ring": {"f":"berserat","y":"bersisik","k":"seperti sutra","s":"halus"},
 "stalk-color-above-ring": {"n":"cokelat","b":"krem","c":"kayu manis","g":"abu-abu","o":"oranye","p":"merah muda","e":"merah","w":"putih","y":"kuning"},
 "stalk-color-below-ring": {"n":"cokelat","b":"krem","c":"kayu manis","g":"abu-abu","o":"oranye","p":"merah muda","e":"merah","w":"putih","y":"kuning"},
 "veil-type": {"p":"sebagian","u":"seluruhnya"},
 "veil-color": {"n":"cokelat","o":"oranye","w":"putih","y":"kuning"},
 "ring-number": {"n":"tidak ada","o":"satu","t":"dua"},
 "ring-type": {"c":"seperti sarang laba-laba","e":"cepat hilang","f":"melebar","l":"besar","n":"tidak ada","p":"menggantung","s":"menyelubungi","z":"zona"},
 "spore-print-color": {"k":"hitam","n":"cokelat","b":"krem","h":"cokelat tua","r":"hijau","o":"oranye","u":"ungu","w":"putih","y":"kuning"},
 "population": {"a":"melimpah","c":"bergerombol","n":"banyak","s":"tersebar","v":"beberapa","y":"soliter"},
 "habitat": {"g":"rumput","l":"daun","m":"padang rumput","p":"jalan setapak","u":"perkotaan","w":"lahan terbengkalai","d":"hutan"},
}


def label(f, v):
    return f"{v} - {ARTI.get(f, {}).get(v, v)}"


@st.cache_resource
def muat():
    return joblib.load("model.joblib")


try:
    paket = muat()
except FileNotFoundError:
    st.error("model.joblib belum ada. Jalankan dulu: python train.py")
    st.stop()

tab1, tab2 = st.tabs(["Prediksi", "Perbandingan Model"])

with tab1:
    kolom = st.columns(2)
    nilai = {}
    for i, (f, opsi) in enumerate(paket["pilihan"].items()):
        nilai[f] = kolom[i % 2].selectbox(
            f, opsi, index=opsi.index(paket["umum"][f]),
            format_func=lambda v, f=f: label(f, v))
    st.caption("Setiap pilihan menampilkan kode huruf dataset beserta artinya.")
    if st.button("Prediksi", type="primary"):
        x = pd.DataFrame([nilai])
        model = paket["model"]
        peluang = model.predict_proba(x)[0, 1]
        if model.predict(x)[0] == 1:
            st.error("Hasil: BERACUN")
        else:
            st.success("Hasil: BISA DIMAKAN")
        st.metric("Estimasi probabilitas beracun", f"{peluang:.1%}")
    st.warning("Untuk pembelajaran saja. Jangan dipakai menentukan jamur aman dimakan.")

with tab2:
    st.write(f"Model terbaik: **{paket['nama']}**")
    st.dataframe(paket["tabel"])
    st.bar_chart(paket["tabel"][["F1 CV", "F1 Uji"]], stack=False)
