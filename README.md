#Text Generation API

##Thông tin sinh viên

Họ tên: Nguyễn Đại Hiếu
MSSV: 24120180

##Model

- Tên: openai-community/gpt2

- Link: https://huggingface.co/openai-community/gpt2

- Chức năng: Sinh văn bản tiếp theo từ prompt cho trước

## Cài đặt thư viện

```bash

pip install -r requirements.txt

```

## Chạy chương trình

```bash

uvicorn main:app --reload

```

## Gọi API

### GET /

```bash

curl http://127.0.0.1:8000/

```

### GET /health

```bash

curl http://127.0.0.1:8000/health

```

### POST /predict

```bash

curl -X POST http://127.0.0.1:8000/predict \\

-H "Content-Type: application/json" \\

-d '{"prompt": "Artificial intelligence is", "max\_length": 100, "num\_sequences": 1}'

```

### Response mẫu

```json

{

 "prompt": "Artificial intelligence is",

 "results": \[

   {

    "sequence": 1,

    "full\_text": "Artificial intelligence is a powerful new field...",

    "generated\_only": "a powerful new field..."

  }

],

"num\_sequences": 1,

"max\_length": 100,

"model": "openai-community/gpt2",

"processing\_time\_ms": 1191.53

}

```

## Video Demo

[Link video](https://drive.google.com/file/d/1FoFtDiv87LR7UbnOcHbOlCC4CFC_Nkc5/view?usp=sharing)
