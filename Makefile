.PHONY: setup activate run-01 run-02 run-03 run-04 run-05 run-06 clean

PYTHON = .venv/bin/python
PIP = .venv/bin/pip

# 初始化：创建虚拟环境 + 安装依赖
setup:
	python -m venv .venv
	$(PIP) install -r requirements.txt
	cp -n .env.example .env 2>/dev/null || true
	@echo "✅ 环境就绪，编辑 .env 填入 API Key"

# 安装依赖
install:
	$(PIP) install -r requirements.txt

# 运行各课程示例
run-01:
	$(PYTHON) 01_api_basics.py

run-02:
	$(PYTHON) 02_prompt_engineering.py

run-03:
	$(PYTHON) 03_function_calling.py

run-04:
	$(PYTHON) 04_agent_loop.py

run-05:
	$(PYTHON) 05_memory.py

run-06:
	$(PYTHON) 06_rag.py

# 清理环境
clean:
	rm -rf .venv __pycache__
