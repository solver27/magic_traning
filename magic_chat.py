# magic_infer.py
import torch
import yaml
import joblib
import sys
from PyQt6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QLineEdit, QPushButton, QScrollArea,
    QLabel, QFrame, QSizePolicy
)
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QPalette
from modeling_magic import MAGIC, MagicConfig, apply_magic_config, MagicTokenizer

# -------------------------------
# CONFIG / CHECKPOINT PATHS
# -------------------------------
MAGIC_CFG_PATH = "MAGIC/magic_config.yaml"
INPUT_PROJ_PATH = "MAGIC/input_proj_ep100.pt"
LM_HEAD_PATH = "MAGIC/lm_head_ep100.pt"
MODEL_PATH = "MAGIC/model_ep100.pt"
LABEL_ENCODER_PATH = "MAGIC/label_encoder.joblib"
SCALER_PATH = "MAGIC/scaler.joblib"
PREPROCESSORS_PATH = "MAGIC/preprocessors.joblib"

DEVICE = torch.device("cpu")

# -------------------------------
# LOAD CONFIG
# -------------------------------
with open(MAGIC_CFG_PATH, "r") as f:
    magic_cfg_dict = yaml.safe_load(f)

magic_cfg = MagicConfig(**magic_cfg_dict)

# -------------------------------
# INSTANTIATE MODEL
# -------------------------------
model_cfg = getattr(magic_cfg, "model", {})
num_encoder_layers = getattr(model_cfg, "num_encoder_layers", 4)
num_decoder_layers = getattr(model_cfg, "num_decoder_layers", 4)
num_virtual_tokens = getattr(model_cfg, "num_virtual_tokens", 0)
d_model = getattr(model_cfg, "d_model", 1024)
vocab_size = getattr(model_cfg, "vocab_size", 50257)

model = MAGIC(
    num_encoder_layers=num_encoder_layers,
    num_decoder_layers=num_decoder_layers,
    num_virtual_tokens=num_virtual_tokens,
    device=DEVICE
)

# Apply MagicConfig
model = apply_magic_config(magic_cfg, model)

# -------------------------------
# LOAD MODEL CHECKPOINTS
# -------------------------------
# Core model
model_ckpt = torch.load(MODEL_PATH, map_location=DEVICE)
model.load_state_dict(model_ckpt)

# Input projection
input_proj_ckpt = torch.load(INPUT_PROJ_PATH, map_location=DEVICE)
in_features, out_features = input_proj_ckpt['weight'].shape[1], input_proj_ckpt['weight'].shape[0]
input_proj = torch.nn.Linear(in_features, out_features).to(DEVICE)
input_proj.load_state_dict(input_proj_ckpt, strict=False)  # allows missing keys

# LM head
lm_head_ckpt = torch.load(LM_HEAD_PATH, map_location=DEVICE)
lm_in_features, lm_out_features = lm_head_ckpt['weight'].shape[1], lm_head_ckpt['weight'].shape[0]
lm_head = torch.nn.Linear(lm_in_features, lm_out_features).to(DEVICE)

# handle missing bias
if "bias" not in lm_head_ckpt:
    lm_head_ckpt["bias"] = torch.zeros(lm_out_features)
lm_head.load_state_dict(lm_head_ckpt, strict=False)

# Preprocessors
label_encoder = joblib.load(LABEL_ENCODER_PATH)
scaler = joblib.load(SCALER_PATH)
preprocessors = joblib.load(PREPROCESSORS_PATH)

# Build tokenizer if available
try:
    tokenizer = MagicTokenizer(model)
except Exception:
    tokenizer = None

# Set to eval mode
model.eval()
input_proj.eval()
lm_head.eval()

# -------------------------------
# INFERENCE FUNCTION
# -------------------------------
def predict_text(input_dict):
    import numpy as np
    import torch

    # -------------------------
    # Convert input dict to feature vector
    # -------------------------
    n_features = scaler.mean_.shape[0]
    X = np.zeros((1, n_features), dtype=float)
    values = list(input_dict.values())
    X[0, :len(values)] = values
    X_scaled = scaler.transform(X)
    X_tensor = torch.tensor(X_scaled, dtype=torch.float32).to(DEVICE)

    # -------------------------
    # Forward pass through input projection and LM head
    # -------------------------
    with torch.no_grad():
        proj = input_proj(X_tensor)       # shape [1, d_model]
        logits = lm_head(proj)            # shape [1, vocab_size]
        pred_token_id = int(logits.argmax(dim=1)[0].cpu().item())

    # -------------------------
    # Decode token into text
    # -------------------------
    pred_text = None
    if tokenizer and hasattr(tokenizer, "decoder") and hasattr(model, "embed_tokens"):
        try:
            # Convert token ID to embedding: shape [batch_size, seq_len, d_model]
            token_tensor = torch.tensor([[pred_token_id]], dtype=torch.long).to(DEVICE)  # [1,1]
            token_emb = model.embed_tokens(token_tensor)  # [1,1,d_model]

            # Feed embedding into decoder
            decoded_tokens = tokenizer.decoder(token_emb)  # should return list of strings
            if isinstance(decoded_tokens, list) and len(decoded_tokens) > 0:
                pred_text = decoded_tokens[0]
            else:
                pred_text = str(pred_token_id)
        except Exception as e:
            print(f"Warning: Tokenizer decoding failed: {e}")
            pred_text = label_encoder.inverse_transform([pred_token_id])[0]
    else:
        # Fallback using label encoder
        pred_text = label_encoder.inverse_transform([pred_token_id])[0]

    return pred_text



from PyQt6.QtCore import Qt

class ChatBubble(QFrame):
    def __init__(self, sender, message, is_user=True):
        super().__init__()
        # ensure visible padding and margin
        self.setStyleSheet("border-radius: 10px; padding: 8px;")
        layout = QVBoxLayout()
        layout.setContentsMargins(8, 6, 8, 6)
        self.setLayout(layout)

        # Bubble color
        color = "#DCF8C6" if is_user else "#FFFFFF"
        # ensure text color is dark so it is visible on light backgrounds
        self.setStyleSheet(f"background-color: {color}; border-radius: 10px; padding: 8px;")

        # Defensive: coerce message to plain string and handle None
        if message is None:
            message = "<empty>"
        message_str = str(message)

        # Label: force plain-text mode so HTML-like tokens don't disappear
        label = QLabel()
        label.setTextFormat(Qt.TextFormat.PlainText)   # treat content as plain text
        label.setText(message_str)
        label.setWordWrap(True)
        label.setStyleSheet("color: #000000; font-size: 14px;")  # explicit color & size

        # Make bubble expand horizontally but allow vertical growth
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)

        layout.addWidget(label)

        # optional: ensure a minimum width so short messages don't collapse
        self.setMinimumWidth(120)
        self.adjustSize()

# in ChatWindow.add_message, add a debug print and ensure wrapper spacing
def add_message(self, message, is_user=True):
    # debug: print raw repr so you can see hidden characters
    print("DEBUG: model response repr:", repr(message))

    bubble = ChatBubble("You" if is_user else "MAGIC", message, is_user=is_user)
    wrapper = QHBoxLayout()
    wrapper.setContentsMargins(0, 0, 0, 0)
    wrapper.setSpacing(10)
    if is_user:
        wrapper.addStretch()
        wrapper.addWidget(bubble)
    else:
        wrapper.addWidget(bubble)
        wrapper.addStretch()
    self.scroll_area_layout.addLayout(wrapper)
    # force layout update and scroll to bottom
    self.scroll_area_widget.adjustSize()
    self.scroll_area.verticalScrollBar().setValue(self.scroll_area.verticalScrollBar().maximum())


class ChatWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("MAGIC Chat")
        self.setGeometry(100, 100, 600, 700)
        self.setup_ui()

    def setup_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(10,10,10,10)
        main_layout.setSpacing(10)

        # Scrollable chat area
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area_widget = QWidget()
        self.scroll_area_layout = QVBoxLayout()
        self.scroll_area_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.scroll_area_widget.setLayout(self.scroll_area_layout)
        self.scroll_area.setWidget(self.scroll_area_widget)
        main_layout.addWidget(self.scroll_area)

        # Input area
        input_layout = QHBoxLayout()
        self.input_line = QLineEdit()
        self.input_line.setPlaceholderText("Type a message...")
        self.input_line.returnPressed.connect(self.send_message)
        self.input_line.setMinimumHeight(40)
        send_button = QPushButton("Send")
        send_button.clicked.connect(self.send_message)
        send_button.setMinimumHeight(40)

        input_layout.addWidget(self.input_line)
        input_layout.addWidget(send_button)
        main_layout.addLayout(input_layout)

    def send_message(self):
        text = self.input_line.text().strip()
        if not text:
            return
        self.add_message(text, is_user=True)
        self.input_line.clear()

        # Convert text to model input
        input_dict = self.text_to_input(text)
        # Get response
        response = predict_text(input_dict)
        self.add_message(response, is_user=False)

    def add_message(self, message, is_user=True):
        bubble = ChatBubble("You" if is_user else "MAGIC", message, is_user=is_user)
        wrapper = QHBoxLayout()
        if is_user:
            wrapper.addStretch()
            wrapper.addWidget(bubble)
        else:
            wrapper.addWidget(bubble)
            wrapper.addStretch()
        self.scroll_area_layout.addLayout(wrapper)
        self.scroll_area.verticalScrollBar().setValue(self.scroll_area.verticalScrollBar().maximum())

    def text_to_input(self, text):
        """
        Converts user text to model input dict.
        Modify according to your MAGIC model's expected input features.
        """
        return {
            "Generator": 0,
            "Category": 1,
            "Input": len(text),
            "Output": 0
        }

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = ChatWindow()
    window.show()
    sys.exit(app.exec())