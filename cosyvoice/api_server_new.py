from fastapi import FastAPI, File, Form, Request
from fastapi.responses import FileResponse, JSONResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.exceptions import RequestValidationError
import uvicorn
from gradio_client import Client, handle_file
import os
import time
import numpy as np
import torch
import torchaudio
import logging
from prompts_config import PROMPT_LIBRARY
import traceback
import shutil

# 配置日志
logging.basicConfig(level=logging.INFO, 
                   format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = FastAPI()

# 配置CORS - 确保允许所有来源
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"],
)

# 添加自定义异常处理
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """自定义验证错误处理器，避免序列化复杂对象"""
    # 简化错误信息，防止序列化错误
    errors = []
    for error in exc.errors():
        error_info = {
            "loc": error.get("loc", []),
            "msg": error.get("msg", ""),
            "type": error.get("type", "")
        }
        errors.append(error_info)
    
    logger.error(f"请求验证错误: {errors}")
    return JSONResponse(
        status_code=422,
        content={"detail": errors},
    )

# 添加通用错误处理
@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """通用异常处理器"""
    logger.error(f"服务器错误: {str(exc)}")
    logger.error(traceback.format_exc())
    return JSONResponse(
        status_code=500,
        content={"error": str(exc)},
    )

# 修改API路由，确保正确处理路径
@app.get("/")
@app.get("/index.html")
async def read_root():
    """提供主页"""
    with open("index.html", "r", encoding="utf-8") as f:
        return HTMLResponse(f.read())

@app.get("/api/prompts")
async def get_prompts(request: Request):
    """获取所有可用的提示音频列表"""
    try:
        # 获取实际的主机名和协议
        forwarded_proto = request.headers.get("X-Forwarded-Proto", "http")
        forwarded_host = request.headers.get("X-Forwarded-Host", request.headers.get("Host", "localhost:8001"))
        base_url = f"{forwarded_proto}://{forwarded_host}/prompts/"
        
        logger.info(f"获取声音列表请求，请求路径: {request.url}, base_url: {base_url}")
        
        # 检查PROMPT_LIBRARY是否为空
        if not PROMPT_LIBRARY:
            logger.warning("PROMPT_LIBRARY为空")
            return JSONResponse(
                status_code=404,
                content={"error": "没有找到可用的声音"},
                headers={
                    "Access-Control-Allow-Origin": "*",
                    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
                    "Access-Control-Allow-Headers": "*",
                }
            )
        
        # 检查音频文件是否存在
        missing_files = []
        for prompt_id, prompt_info in PROMPT_LIBRARY.items():
            if not os.path.exists(prompt_info["audio_path"]):
                missing_files.append(prompt_info["audio_path"])
        
        if missing_files:
            logger.warning(f"以下音频文件不存在: {missing_files}")
            return JSONResponse(
                status_code=404,
                content={"error": f"以下音频文件不存在: {missing_files}"},
                headers={
                    "Access-Control-Allow-Origin": "*",
                    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
                    "Access-Control-Allow-Headers": "*",
                }
            )
        
        prompts_list = [
            {
                "id": prompt_id,
                "name": prompt_info["name"],
                "text": prompt_info["text"],
                "audio_path": base_url + os.path.basename(prompt_info["audio_path"])
            }
            for prompt_id, prompt_info in PROMPT_LIBRARY.items()
        ]
        
        logger.info(f"成功返回{len(prompts_list)}个声音")
        return JSONResponse(
            content={"prompts": prompts_list},
            headers={
                "Access-Control-Allow-Origin": "*",
                "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
                "Access-Control-Allow-Headers": "*",
            }
        )
    except Exception as e:
        logger.error(f"获取声音列表失败: {str(e)}")
        logger.error(traceback.format_exc())
        return JSONResponse(
            status_code=500,
            content={"error": str(e)},
            headers={
                "Access-Control-Allow-Origin": "*",
                "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
                "Access-Control-Allow-Headers": "*",
            }
        )

def move_audio_file(source_path, output_dir="output1"):
    """将音频文件移动到指定目录"""
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    # 生成新的文件名
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    filename = f"generated_audio_{timestamp}.wav"
    output_path = os.path.join(output_dir, filename)
    
    # 复制文件到新位置
    shutil.copy2(source_path, output_path)
    logger.info(f"已将音频文件从 {source_path} 复制到 {output_path}")
    
    # 删除原始文件
    try:
        os.remove(source_path)
        logger.info(f"已删除原始文件: {source_path}")
        
        # 尝试删除临时目录
        temp_dir = os.path.dirname(source_path)
        if os.path.exists(temp_dir) and len(os.listdir(temp_dir)) == 0:
            os.rmdir(temp_dir)
            logger.info(f"已删除空的临时目录: {temp_dir}")
    except Exception as e:
        logger.warning(f"删除原始文件时出错: {str(e)}")
    
    return output_path

@app.post("/generate")
async def generate_audio(
    request: Request,
    tts_text: str = Form(...),
    voice_id: str = Form(...),
    speed: float = Form(default=1.0),
    seed: int = Form(default=0)
):
    try:
        # 记录请求信息
        logger.info(f"收到音频生成请求 - 文本长度: {len(tts_text)}, 选择声音ID: {voice_id}")
        logger.info(f"请求头: {dict(request.headers)}")
        
        # 获取请求的主机名和协议
        forwarded_proto = request.headers.get("X-Forwarded-Proto", "http")
        forwarded_host = request.headers.get("X-Forwarded-Host", request.headers.get("Host", "localhost:8001"))
        base_url = f"{forwarded_proto}://{forwarded_host}"
        
        # 从PROMPT_LIBRARY获取声音信息
        if voice_id not in PROMPT_LIBRARY:
            return JSONResponse(
                status_code=400,
                content={"error": f"无效的声音ID: {voice_id}"},
                headers={
                    "Access-Control-Allow-Origin": "*",
                    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
                    "Access-Control-Allow-Headers": "*",
                }
            )
        
        voice_info = PROMPT_LIBRARY[voice_id]
        prompt_text = voice_info["text"]
        audio_path = voice_info["audio_path"]
        
        # 验证音频文件存在
        if not os.path.exists(audio_path):
            return JSONResponse(
                status_code=404,
                content={"error": f"音频文件不存在: {audio_path}"},
                headers={
                    "Access-Control-Allow-Origin": "*",
                    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
                    "Access-Control-Allow-Headers": "*",
                }
            )
        
        logger.info(f"使用预设音频文件: {audio_path}, 文本: {prompt_text}")
        
        # 调用CosyVoice API
        logger.info("正在调用CosyVoice API")
        client = Client("http://localhost:7860/")
        result = client.predict(
            tts_text=tts_text,
            mode_checkbox_group="3s极速复刻",
            sft_dropdown="",
            prompt_text=prompt_text,
            prompt_wav=handle_file(audio_path),
            instruct_text="",
            seed=seed,
            speed=speed,
            fn_index=0
        )
        
        logger.info(f"CosyVoice API调用完成，结果类型: {type(result)}")
        
        # 处理不同类型的返回结果
        if isinstance(result, tuple) and len(result) == 2:
            # 如果返回的是(sample_rate, audio_data)元组
            sample_rate, audio_data = result
            logger.info(f"获取到音频数据，采样率: {sample_rate}, 数据类型: {type(audio_data)}")
            output_path = save_audio(sample_rate, audio_data)
            logger.info(f"音频生成成功，已保存到: {output_path}")
        elif isinstance(result, str) and os.path.exists(result):
            # 如果返回的是文件路径
            logger.info(f"获取到音频文件路径: {result}")
            output_path = move_audio_file(result)
            logger.info(f"音频文件已移动到: {output_path}")
        else:
            logger.error(f"生成音频失败，返回结果类型: {type(result)}, 值: {result}")
            return JSONResponse(
                status_code=500,
                content={"error": "生成音频失败或格式不支持"},
                headers={
                    "Access-Control-Allow-Origin": "*",
                    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
                    "Access-Control-Allow-Headers": "*",
                }
            )
        
        # 返回音频文件URL
        file_url = f"{base_url}/output1/{os.path.basename(output_path)}"
        response = JSONResponse(
            content={
                "success": True,
                "audio_url": file_url,
                "message": "音频生成成功"
            }
        )
        
        # 添加CORS头
        response.headers["Access-Control-Allow-Origin"] = "*"
        response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        response.headers["Access-Control-Allow-Headers"] = "*"
        response.headers["Access-Control-Max-Age"] = "3600"
        
        return response
            
    except Exception as e:
        logger.error(f"生成音频失败: {str(e)}")
        logger.error(traceback.format_exc())
        return JSONResponse(
            status_code=500,
            content={"error": str(e)},
            headers={
                "Access-Control-Allow-Origin": "*",
                "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
                "Access-Control-Allow-Headers": "*",
            }
        )

# 添加 OPTIONS 请求处理
@app.options("/generate")
async def generate_audio_options():
    """处理预检请求"""
    return JSONResponse(
        content={},
        headers={
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
            "Access-Control-Allow-Headers": "*",
            "Access-Control-Max-Age": "3600",
        }
    )

@app.options("/{path:path}")
async def options_handler(path: str):
    """处理所有路径的OPTIONS预检请求"""
    return JSONResponse(
        content={},
        headers={
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
            "Access-Control-Allow-Headers": "Content-Type, Accept, Origin",
            "Access-Control-Max-Age": "3600"
        }
    )

def save_audio(sample_rate, audio_data, output_dir="output1"):
    """保存音频文件"""
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_file = os.path.join(output_dir, f"generated_audio_{timestamp}.wav")
    
    if isinstance(audio_data, np.ndarray):
        if len(audio_data.shape) == 1:
            audio_data = np.expand_dims(audio_data, 0)
        audio_data = torch.from_numpy(audio_data)
    
    torchaudio.save(output_file, audio_data, sample_rate)
    return output_file

# 挂载静态文件目录 - 注意：在定义API端点之后挂载
try:
    if not os.path.exists("prompts"):
        os.makedirs("prompts")
        logger.warning("创建了prompts目录，请确保将音频文件放入其中")
    app.mount("/prompts", StaticFiles(directory="prompts"), name="prompts")
    logger.info("成功挂载prompts目录")
except Exception as e:
    logger.error(f"挂载prompts目录失败: {str(e)}")

# 挂载输出目录
try:
    if not os.path.exists("output1"):
        os.makedirs("output1")
        logger.info("创建了output1目录用于存放生成的音频文件")
    app.mount("/output1", StaticFiles(directory="output1"), name="output1")
    logger.info("成功挂载output1目录")
except Exception as e:
    logger.error(f"挂载output1目录失败: {str(e)}")

if __name__ == "__main__":
    # 确保目录存在
    os.makedirs("output1", exist_ok=True)
    
    # 打印配置信息
    logger.info("=== CosyVoice API服务器配置 ===")
    logger.info(f"工作目录: {os.getcwd()}")
    logger.info(f"prompts目录: {os.path.abspath('prompts')}")
    logger.info(f"输出目录: {os.path.abspath('output1')}")
    logger.info(f"可用声音: {list(PROMPT_LIBRARY.keys())}")
    for prompt_id, prompt_info in PROMPT_LIBRARY.items():
        audio_path = prompt_info["audio_path"]
        if os.path.exists(audio_path):
            logger.info(f"声音 {prompt_id} 的音频文件存在: {audio_path}")
        else:
            logger.warning(f"声音 {prompt_id} 的音频文件不存在: {audio_path}")
    
    print("服务器已启动，请访问 http://localhost:8001/index.html")
    uvicorn.run(app, host="0.0.0.0", port=8001) 