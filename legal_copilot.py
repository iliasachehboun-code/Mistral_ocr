import os
import time
import faiss
import numpy as np
from mistralai import Mistral

api_key = os.environ.get("MISTRAL_API_KEY")
if not api_key:
    raise EnvironmentError(
        " Erreur : La variable d'environnement MISTRAL_API_KEY n'est pas définie.\n"
        "  Exécutez d'abord :\n"
        "   $env:MISTRAL_API_KEY='ta_cle_ici'  (PowerShell)\n"
        "   ou\n"
        "   export MISTRAL_API_KEY='ta_cle_ici' (Linux/Mac)\n"
    )

client = Mistral(api_key=api_key)

def ocr_pdf():
    pdf_path = "pdf/light-duty-vehicules.pdf"
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f" Le fichier '{pdf_path}' est introuvable. Vérifie le chemin.")

    uploaded_pdf = client.files.upload(
        file={
            "file_name": "light-duty-vehicules.pdf",
            "content": open(pdf_path, "rb"),
        },
        purpose="ocr"
    )

    signed_url = client.files.get_signed_url(file_id=uploaded_pdf.id)

    print(" Starting OCR request...")
    ocr_response = client.ocr.process(
        model="mistral-ocr-latest",
        document={
            "type": "document_url",
            "document_url": signed_url.url,
        },
        include_image_base64=True
    )
    print(" OCR request completed.")

    with open("ocr_response.md", "w", encoding="utf-8", errors="replace") as f:
        f.write("\n".join([page.markdown for page in ocr_response.pages]))

def get_text_embedding(input_text):
    embeddings_batch_response = client.embeddings.create(
        model="mistral-embed",
        inputs=input_text
    )
    return embeddings_batch_response.data[0].embedding

def run_mistral(user_message, model="mistral-large-latest"):
    messages = [{"role": "user", "content": user_message}]
    chat_response = client.chat.complete(model=model, messages=messages)
    return chat_response.choices[0].message.content

def main():
    ocr_pdf()

    with open("ocr_response.md", "r", encoding="utf-8") as f:
        text = f.read()

    chunk_size = 2048
    chunks = [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]

    print(f"📦 Génération des embeddings pour {len(chunks)} chunks...")
    text_embeddings = []
    for chunk in chunks:
        embedding = get_text_embedding(chunk)
        text_embeddings.append(embedding)
        time.sleep(2)  

    text_embeddings = np.array(text_embeddings)

    d = text_embeddings.shape[1]
    index = faiss.IndexFlatL2(d)
    index.add(text_embeddings)

    question = input("\n🔎 Entre ta question : ")
    question_embeddings = np.array([get_text_embedding(question)])

    D, I = index.search(question_embeddings, k=2)
    retrieved_chunk = [chunks[i] for i in I.tolist()[0]]

    print("\n📚 Chunks sélectionnés :")
    for i, chunk in enumerate(retrieved_chunk, 1):
        print(f"\n--- Chunk {i} ---\n{chunk[:500]}...\n")

    prompt = f"""
    Voici des extraits du document :
    ---------------------
    {retrieved_chunk}
    ---------------------
    Réponds à la question ci-dessous uniquement à partir de ces extraits.
    Question : {question}
    Réponse :
    """

    response = run_mistral(prompt)

    print("\n🤖 Réponse :\n", response)

if __name__ == "__main__":
    main()
