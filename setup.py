from setuptools import setup

setup(
    name="fuzzfair-intersections",
    version="1.0.0",
    packages=["fuzzfair"],
    python_requires=">=3.11",
    install_requires=[
        "numpy==2.3.5",
        "scipy==1.17.0",
        "pandas==2.2.3",
        "scikit-learn==1.8.0",
        "threadpoolctl>=3.5",
    ],
    extras_require={
        "paper": [
            "matplotlib==3.10.8",
            "xlrd==2.0.1",
            "fairlearn==0.14.0",
            "torch==2.15.0",
            "tokenizers==0.23.3",
            "onnxruntime==1.32.0",
        ],
    },
)
