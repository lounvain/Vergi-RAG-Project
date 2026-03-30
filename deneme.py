import pandas as pd
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_ollama import ChatOllama
from langchain_classic.chains import RetrievalQA
from langchain_classic.prompts import PromptTemplate

# 1. EXCEL OKUMA
df = pd.read_excel("ozelgeler.xlsx")
dokumanlar = []
for index, row in df.iterrows():
    icerik = f"KONU: {row['Konu']}\n\nİÇERİK: {row['Metin']}"
    etiketler = {
        "ozelge_no": str(row['Ozelge_Sayısı']),
        "kanun_no": str(row['Kanun_No']),
        "tarih": str(row['Tarih'])
    }
    dokumanlar.append(Document(page_content=icerik, metadata=etiketler))

# 2. EMBEDDING VE VEKTÖR VERİTABANI
print("Sistem hafızası yükleniyor...")
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2" 
)
veritabani = Chroma.from_documents(documents=dokumanlar, embedding=embeddings)

# 3. LOCAL LLM
print("Yerel Zeka (Llama 3.2) bağlanıyor...")
llm = ChatOllama(model="llama3.2:3b", temperature=0)

# 4. PROMPT ENGINEERING
prompt_template = """Sen bir Türk vergi hukuku uzmanısın. Görevin aşağıdaki resmi vergi özelgelerine dayanarak soruyu cevaplamaktır.

ZORUNLU KURALLAR:
- Sadece aşağıdaki özelgelerde yazanı söyle, yorum katma.
- Özelgede "istisna UYGULANMAZ" veya "vergi ödenir" yazıyorsa bunu açıkça ve kesin olarak belirt.
- Özelgede "istisna UYGULANIR" veya "vergi ödenmez" yazıyorsa bunu açıkça ve kesin olarak belirt.
- Kesinlikle tahmin yürütme veya özelge dışı bilgi ekleme.

VERGİ ÖZELGELERİ:
{context}

SORU: {question}

CEVAP (yalnızca özelgelere dayanarak):"""

prompt = PromptTemplate(
    template=prompt_template,
    input_variables=["context", "question"]
)

# 5. RAG ZİNCİRİ
retriever = veritabani.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 1} # Sadece en alakalı tek bir belge gelsin
)

rag_zinciri = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=retriever,
    return_source_documents=True,
    chain_type_kwargs={"prompt": prompt}
)

print("\n--- VANILLA RAG SİSTEMİ HAZIR ---")

# 6. ETKİLEŞİMLİ DÖNGÜ
while True:
    soru = input("\nVergi sorunuzu yazın (Çıkış için 'q'): ")
    if soru.lower() == 'q':
        break

    print("Dökümanlar taranıyor ve cevap üretiliyor...")
    sonuc = rag_zinciri.invoke({"query": soru})

    print("\n--- YAPAY ZEKA CEVABI ---")
    print(sonuc["result"])

    print("\n--- KAYNAK ÖZELGELER ---")
    for i, doc in enumerate(sonuc['source_documents']):
        print(f"{i+1}. Özelge No: {doc.metadata['ozelge_no']} | Tarih: {doc.metadata['tarih']}")