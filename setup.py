from setuptools import find_packages, setup

setup(
    name="compound-active-learning",
    version="1.0.0",
    description="UA-OST compound active learning — one iteration per run",
    long_description=open("README.md", encoding="utf-8").read(),
    long_description_content_type="text/markdown",
    packages=find_packages(),
    py_modules=["main"],
    python_requires=">=3.9",
    install_requires=[
        "torch>=1.12",
        "transformers>=4.30",
        "pandas>=1.3",
        "numpy>=1.21",
        "scikit-learn>=1.0",
        "scipy>=1.7",
        "scikit-learn-extra>=0.3.0",
        "rdkit-pypi>=2022.9.5",
    ],
    extras_require={"dev": ["pytest>=7.0"]},
    entry_points={
        "console_scripts": [
            "compound-al=main:main",
        ],
    },
)
