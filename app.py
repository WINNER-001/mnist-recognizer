import torch
import numpy as np
import gradio as gr
from PIL import Image
from model import MNISTModel
from torchvision import transforms

# 配置设备（自动选择GPU/CPU）
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 加载模型
model = MNISTModel().to(device)
model_loaded = False
try:
    model.load_state_dict(torch.load("../models/best_model.pth", map_location=device))
    model.eval()
    model_loaded = True
    print("模型加载成功！")

    # 模型推理测试
    test_tensor = torch.randn(1, 1, 28, 28).to(device)
    with torch.no_grad():
        model(test_tensor)
    print("模型推理测试通过 ✔️")

except FileNotFoundError:
    print("警告：未找到模型文件，请先运行 train.py 训练模型")
except Exception as e:
    print(f"模型加载失败: {str(e)}")

# 图像预处理（与训练严格一致）
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])


def predict_digit(sketch_input):
    """兼容所有Gradio版本的预测函数，确保手绘内容正确提取"""
    # 1. 解析手绘输入（兼容不同版本返回格式）
    if isinstance(sketch_input, dict):
        # 提取可能的图像键（不同版本键名不同）
        image = sketch_input.get("image") or sketch_input.get("composite")
        if image is None or image.size == 0:
            return "请在画板手绘数字（0-9）"
    else:
        image = sketch_input

    # 2. 图像有效性校验
    if image is None or len(image.shape) < 2:
        return "未检测到有效图像，请重新绘制"

    # 3. 处理通道（兼容RGB/RGBA）
    try:
        # 转为RGB（丢弃透明通道）
        if len(image.shape) == 3 and image.shape[2] == 4:
            image = image[:, :, :3]
        # 转为灰度图
        pil_image = Image.fromarray(image.astype(np.uint8)).convert("L")
    except Exception as e:
        return f"图像转换失败: {str(e)}"

    # 4. 预处理（适配MNIST数据格式）
    pil_image = pil_image.resize((28, 28), Image.LANCZOS)  # 缩放到28x28
    image_np = np.array(pil_image)

    # 增强对比度：确保数字清晰
    threshold = 150  # 阈值调整，确保黑色数字被保留
    image_np = np.where(image_np < threshold, 0, 255).astype(np.uint8)

    # 反转颜色（黑笔白画布 → 黑底白字，匹配MNIST）
    image_np = 255 - image_np
    image_np = image_np / 255.0  # 归一化到[0,1]

    # 调试：打印预处理结果
    print("预处理后形状:", image_np.shape)
    print("数字区域示例:\n", image_np[10:15, 10:15])

    # 5. 模型推理
    try:
        tensor = transform(image_np).unsqueeze(0).to(device, dtype=torch.float32)
        model.to(torch.float32)
        with torch.no_grad():
            output = model(tensor)
            probabilities = torch.nn.functional.softmax(output[0], dim=0)
            predicted_digit = torch.argmax(probabilities).item()
            confidence = probabilities[predicted_digit].item() * 100

        return f"预测结果: {predicted_digit}\n可信度: {confidence:.2f}%"

    except Exception as e:
        return f"推理失败: {str(e)}"


# 创建界面（兼容所有Gradio版本）
with gr.Blocks(title="MNIST手写体识别") as demo:
    gr.Markdown("## MNIST手写体数字识别（最终兼容版）")
    gr.Markdown("在下方画板手绘数字（0-9），点击识别按钮查看结果")

    # 核心修复：移除所有版本不兼容参数
    sketchpad = gr.Sketchpad(
        height=200,
        width=200,
        label="手绘区域"
    )

    output = gr.Textbox(
        label="识别结果",
        lines=3,
        placeholder="识别结果将显示在此"
    )

    with gr.Row():
        recognize_btn = gr.Button("识别", variant="primary")
        clear_btn = gr.Button("清除画板")

    # 绑定事件
    recognize_btn.click(
        fn=predict_digit,
        inputs=sketchpad,
        outputs=output
    )
    clear_btn.click(
        fn=lambda: None,
        inputs=None,
        outputs=sketchpad,
        queue=False
    )

    # 使用提示
    gr.Markdown("""
    ### 手绘提示：
    1. 用黑色画笔，尽量画粗、画清晰  
    2. 数字居中，占满画板大部分区域  
    3. 避免画出边界或多余线条  
    """)

    # 模型状态提示
    if model_loaded:
        gr.Markdown("**状态：模型已加载，可正常识别**")
    else:
        gr.Markdown("**状态：模型未加载，请先运行 `train.py`**")

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        debug=True
    )
