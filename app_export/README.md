# AI Question & Answer Generator

An intelligent web application that automatically generates multiple-choice questions and extracts precise answers from user-provided text or images. 

## ⚙️ System Flow

1. **Input Stage:** Users can upload multiple images containing text, or simply paste raw text that they want to generate questions from.
2. **Text Extraction:** If images are uploaded, the system automatically extracts the text using OCR (Optical Character Recognition). If raw text is provided, it skips directly to the next step.
3. **Question & Answer Generation:** The extracted text is processed by a custom pretrained NLP model (fine-tuned on Stanford QA / JaQuAD datasets). The model intelligently generates 3 to 5 questions based on the context, and then extracts the precise short answers for those questions.
4. **Distractor Generation:** The system automatically picks out other relevant nouns from the text to serve as natural distractors (incorrect options) for the multiple-choice format.
5. **Account Management:** All generated questions, answers, and history will be saved securely to each individual user's personal account.

## 🚀 Features
- **Multimodal Input:** Support for both direct text input and image uploads (OCR).
- **Self-QA Pipeline:** The model handles both Question Generation (QG) and precise Answer Extraction (QA) natively.
- **Multilingual Support:** Uses DeepL API to handle translations seamlessly between Japanese and English during the generation pipeline.
- **User Authentication:** Simple user registration and login system to save individual progress.

## 🛠️ Setup Instructions

1. Clone this repository to your local machine.
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Set up your `.env` file with your DeepL API key:
   ```env
   DEEPL_API_KEY=your_api_key_here
   ```
4. Place your pretrained model folder (e.g., `mende`) in the root directory.
5. Run the application:
   ```bash
   python app.py
   ```
6. Open your browser and navigate to `http://127.0.0.1:5000`.
