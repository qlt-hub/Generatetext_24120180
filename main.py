# ================================================================
# IMPORT THƯ VIỆN
# ================================================================

# FastAPI: framework xây dựng Web API
from fastapi import FastAPI, HTTPException

# BaseModel: định nghĩa cấu trúc dữ liệu input
# field_validator: kiểm tra dữ liệu đầu vào
from pydantic import BaseModel, field_validator

# pipeline: load và chạy model HuggingFace
from transformers import pipeline

# Optional: trường có thể có hoặc không
from typing import Optional

# time: đo thời gian xử lý
import time


# ================================================================
# KHỞI TẠO ỨNG DỤNG FASTAPI
# ================================================================
app = FastAPI(
    title="Text Generation API",
    description="API sinh văn bản tiếp theo dùng openai-community/gpt2",
    version="1.0.0",
)


# ================================================================
# LOAD MODEL KHI SERVER KHỞI ĐỘNG
# ================================================================

# Model GPT2: model sinh văn bản phổ biến của OpenAI
MODEL_NAME = "openai-community/gpt2"

# Biến toàn cục lưu model sau khi load
generator = None

# Chạy tự động khi server khởi động
# Load model 1 lần duy nhất để tiết kiệm thời gian
@app.on_event("startup")
def load_model():
    global generator
    print(f"Loading model: {MODEL_NAME} ...")
    
    # pipeline("text-generation"): tạo pipeline sinh văn bản
    generator = pipeline("text-generation", model=MODEL_NAME)
    print("Model loaded successfully!")


# ================================================================
# ĐỊNH NGHĨA CẤU TRÚC DỮ LIỆU INPUT
# ================================================================
class GenerateRequest(BaseModel):
    
    # prompt: câu mở đầu để model tiếp tục viết, bắt buộc
    prompt: str
    
    # max_length: tổng độ dài văn bản (prompt + sinh thêm)
    # Mặc định 100 token
    max_length: Optional[int] = 100
    
    # num_sequences: số lượng đoạn văn muốn sinh ra
    # Mặc định 1, tối đa 3
    num_sequences: Optional[int] = 1

    # Validate trường prompt
    @field_validator("prompt")
    @classmethod
    def validate_prompt(cls, v):
        # Không được để trống
        if not v or not v.strip():
            raise ValueError("Trường 'prompt' không được để trống.")
        
        # Tối thiểu 3 ký tự
        if len(v.strip()) < 3:
            raise ValueError("Prompt quá ngắn (tối thiểu 3 ký tự).")
        
        # Tối đa 500 ký tự
        if len(v) > 500:
            raise ValueError("Prompt quá dài (tối đa 500 ký tự).")
        
        return v.strip()


# ================================================================
# ENDPOINT 1: GET /
# Trả về thông tin giới thiệu hệ thống
# ================================================================
@app.get("/")
def root():
    return {
        "name": "Text Generation API",
        "description": "API sinh văn bản tiếp theo từ prompt cho trước",
        "model": MODEL_NAME,
        "endpoints": {
            "GET  /":        "Thông tin hệ thống",
            "GET  /health":  "Kiểm tra trạng thái hoạt động",
            "POST /predict": "Sinh văn bản tiếp theo",
        },
    }


# ================================================================
# ENDPOINT 2: GET /health
# Kiểm tra server và model có hoạt động không
# ================================================================
@app.get("/health")
def health():
    return {
        "status": "ok" if generator is not None else "model_not_loaded",
        "model": MODEL_NAME,
    }


# ================================================================
# ENDPOINT 3: POST /predict
# Nhận prompt → gọi model GPT2 → trả văn bản sinh ra
# ================================================================
@app.post("/predict")
def predict(req: GenerateRequest):
    
    # Kiểm tra model đã load chưa
    if generator is None:
        raise HTTPException(
            status_code=503,
            detail="Model chưa được load. Vui lòng thử lại sau."
        )

    # Giới hạn max_length từ 10 đến 300
    max_length = req.max_length
    if not max_length or max_length < 10:
        max_length = 10
    if max_length > 300:
        max_length = 300

    # Giới hạn num_sequences từ 1 đến 3
    num_sequences = req.num_sequences
    if not num_sequences or num_sequences < 1:
        num_sequences = 1
    if num_sequences > 3:
        num_sequences = 3

    try:
        # Bắt đầu đo thời gian
        start = time.time()

        # Gọi model sinh văn bản
        # truncation=True: tự cắt nếu prompt quá dài
        # do_sample=True: sinh văn bản ngẫu nhiên, đa dạng hơn
        # temperature=0.7: mức độ sáng tạo (0=máy móc, 1=ngẫu nhiên)
        # top_p=0.9: chỉ chọn từ trong top 90% xác suất
        output = generator(
            req.prompt,
            max_length=max_length,
            num_return_sequences=num_sequences,
            truncation=True,
            do_sample=True,
            temperature=0.9,
            top_p=0.92,
            repetition_penalty=1.5, 
            no_repeat_ngram_size=3, # Không lặm cụm 3 từ liên tiếp
        )

        # Tính thời gian xử lý
        elapsed = (time.time() - start) * 1000

        # Lấy phần văn bản sinh thêm (bỏ phần prompt gốc)
        results = []
        for i, item in enumerate(output):
            full_text = item["generated_text"]
            
            # Tách phần model sinh thêm ra khỏi prompt gốc
            generated_only = full_text[len(req.prompt):].strip()
            
            results.append({
                "sequence": i + 1,           # thứ tự đoạn văn
                "full_text": full_text,       # toàn bộ văn bản (prompt + sinh thêm)
                "generated_only": generated_only,  # phần model sinh thêm
            })

        # Trả về JSON có cấu trúc rõ ràng
        return {
            "prompt": req.prompt,                      # prompt gốc
            "results": results,                        # danh sách văn bản sinh ra
            "num_sequences": num_sequences,            # số đoạn văn sinh ra
            "max_length": max_length,                  # độ dài tối đa
            "model": MODEL_NAME,                       # tên model
            "processing_time_ms": round(elapsed, 2),  # thời gian xử lý
        }

    # Bắt lỗi trong quá trình gọi model
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Lỗi khi sinh văn bản: {str(e)}"
        )