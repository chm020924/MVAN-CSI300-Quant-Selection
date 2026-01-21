from setuptools import setup, find_packages

setup(
    name="hs300_stock_selection",
    version="0.1.0",
    author="AI Financial Researcher",
    author_email="ai@financial.research",
    description="沪深300成分股多视角注意力神经网络选股系统",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    url="",
    packages=find_packages(),
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.20.0",
        "pandas>=1.3.0",
        "scikit-learn>=1.0.0",
        "torch>=1.10.0",
        "matplotlib>=3.3.0",
        "seaborn>=0.11.0",
        "tqdm>=4.50.0",
        "lightgbm>=3.2.0",
        "pyarrow>=7.0.0",
    ],
) 