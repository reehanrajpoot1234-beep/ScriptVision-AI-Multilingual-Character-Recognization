import re
import tempfile
from pathlib import Path
 
import numpy as np
import keras
import tensorflow as tf
 
ROOT = Path(__file__).resolve().parent
 
# 1. Convert every .keras model to .tflite and check the outputs match
models = list(ROOT.glob("*/models/*.keras"))
if len(models) != 4:
    raise SystemExit(f"Expected 4 models, found {len(models)}")
 
for path in models:
    model = keras.models.load_model(path, compile=False)
 
    with tempfile.TemporaryDirectory() as folder:
        model.export(folder)
        data = tf.lite.TFLiteConverter.from_saved_model(folder).convert()
 
    path.with_suffix(".tflite").write_bytes(data)
 
    net = tf.lite.Interpreter(model_content=data)
    net.allocate_tensors()
    shape = (1, *model.input_shape[1:])
    sample = np.random.default_rng(1).random(shape).astype(np.float32)
    net.set_tensor(net.get_input_details()[0]["index"], sample)
    net.invoke()
    lite = net.get_tensor(net.get_output_details()[0]["index"])
    original = model(sample, training=False).numpy()
 
    if not np.allclose(lite, original, atol=1e-3):
        raise SystemExit(f"Outputs do not match: {path.name}")
 
    print("Converted:", path.name)
 
# 2. Patch services/model_manager.py
WRAPPER = '''try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    import tensorflow as tf
    Interpreter = tf.lite.Interpreter
'''
 
CLASS = '''class TFLiteModel:
 
    def __init__(self, path):
        self.net = Interpreter(model_path=str(path), num_threads=CPU_THREADS)
        self.net.allocate_tensors()
        self.input = self.net.get_input_details()[0]
        self.output = self.net.get_output_details()[0]
        self.input_shape = tuple(self.input["shape"])
        self.output_shape = tuple(self.output["shape"])
 
    def __call__(self, image, training=False):
        self.net.set_tensor(self.input["index"], image)
        self.net.invoke()
        return self.net.get_tensor(self.output["index"])
 
 
class ModelManager:'''
 
 
def patch(text, pattern, new):
    text, count = re.subn(pattern, lambda m: new, text, count=1)
    if count != 1:
        raise SystemExit(f"Could not find: {pattern}")
    return text
 
 
manager = ROOT / "services" / "model_manager.py"
code = manager.read_text(encoding="utf-8-sig")
 
if "TFLiteModel" not in code:
    code = patch(code, r"import tensorflow as tf\s+import keras\n", WRAPPER)
    code = patch(code, r"try:\s+tf\.config[\s\S]*?(?=class ModelManager)", "")
    code = patch(code, r"class ModelManager:", CLASS)
    code = patch(
        code,
        r"keras\.models\.load_model\([\s\S]*?\)",
        'TFLiteModel(model_path.with_suffix(".tflite"))'
    )
    code = patch(code, r"\.numpy\(\)\[0\]", "[0]")
    code = patch(code, r"[ \t]*keras\.backend\.clear_session\(\)\n", "")
    manager.write_text(code, encoding="utf-8")
 
# 3. Vercel's disk is read-only, so creating a folder must not crash
config = ROOT / "config.py"
code = config.read_text(encoding="utf-8-sig")
old = "UPLOAD_DIR.mkdir(parents=True, exist_ok=True)"
 
if "except OSError" not in code:
    code = patch(
        code,
        re.escape(old),
        f"try:\n    {old}\nexcept OSError:\n    pass"
    )
    config.write_text(code, encoding="utf-8")
 
# 4. Small requirements file for Vercel
(ROOT / "requirements.txt").write_text(
    "Flask==3.1.3\n"
    "numpy==2.4.6\n"
    "opencv-python-headless==5.1.0.95\n"
    "pillow==13.0.0\n"
    "ai-edge-litert\n",
    encoding="ascii"
)
 
print("DONE. Now test with: python app.py")