from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn
import os
from dotenv import load_dotenv
import google.generativeai as genai

# --- 1. 加载环境变量 ---
# 这会从你创建的 .env 文件中读取 GEMINI_API_KEY
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    # 如果没有找到API Key，就报错
    raise ValueError("GEMINI_API_KEY not found in .env file or environment variables. Please check your .env file.")

# --- 2. 配置Google Gemini API ---
genai.configure(api_key=GEMINI_API_KEY)
# 选择一个Gemini模型。'gemini-pro' 适合文本对话。
model = genai.GenerativeModel('gemini-pro')

# --- 3. 初始化FastAPI应用 ---
app = FastAPI(
    title="桌面宠物AI大脑",
    description="为你的桌面宠物提供智能回复和建议。",
    version="1.0.0"
)

# --- 4. 定义API请求和响应的数据格式 ---
# 树莓派发送给AI大脑的数据格式
class PromptRequest(BaseModel):
    user_input: str  # 用户在树莓派上输入的问题
    pet_status: str  # 宠物的当前状态（饥饿度、开心度等），让AI了解情况

# AI大脑返回给树莓派的数据格式
class AIResponse(BaseModel):
    ai_reply: str # AI生成的回复

# --- 5. 创建API端点 ---
@app.post("/pet_brain_query", response_model=AIResponse, summary="向宠物AI大脑提问")
async def pet_brain_query(request_body: PromptRequest):
    """
    接收来自树莓派的请求，并使用Gemini生成一个宠物风格的回复。
    """
    try:
        # 构造给AI的完整提示。
        # 这里的“系统指令”非常重要，它告诉AI它应该扮演什么角色。
        full_prompt = (
            f"你是一个可爱、活泼的虚拟桌面宠物AI。你的名字叫'小派'。你的任务是根据用户输入和当前宠物状态，"
            f"以宠物的口吻或作为宠物助手给出回复。回复要简短有趣，充满个性，不要说自己是AI模型，也不要说自己不能感知。\n\n"
            f"当前宠物状态: {request_body.pet_status}\n"
            f"用户输入: {request_body.user_input}\n\n"
            f"小派的回复: " # 引导AI以“小派的回复”开头
        )

        # 调用Gemini API来生成内容
        response = model.generate_content(full_prompt)
        ai_reply_text = response.text # 获取AI的文本回复

        # 返回AI的回复
        return AIResponse(ai_reply=ai_reply_text)
    except Exception as e:
        # 如果AI处理请求失败，返回一个500错误
        print(f"Error calling Gemini API: {e}")
        raise HTTPException(status_code=500, detail=f"AI大脑处理请求失败: {str(e)}")

# --- 6. 本地测试 (可选，但推荐) ---
# PyCharm会使用Run Configuration来运行，所以这个if __name__ == "__main__": 块在部署时不会直接用到，
# 但保留它是一个好习惯，方便在没有PyCharm时直接运行。
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)