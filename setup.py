"""
Setup script for Hydrogen Lattice VQE/QITE package.
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="hydrogen_lattice_vqe",
    version="0.1.0",
    author="William P. Comaskey",
    author_email="comaske1@unlv.nevada.edu",
    description="Quantum simulation of hydrogen lattices using VQE and QITE",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/hydrogen_lattice_vqe",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Physics",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
    ],
    python_requires=">=3.9",
    install_requires=[
        "qiskit>=1.0.0",
        "numpy>=1.24.0",
        "scipy>=1.10.0",
        "matplotlib>=3.7.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "pytest-cov>=4.0.0",
            "black>=23.0.0",
            "isort>=5.12.0",
            "mypy>=1.0.0",
        ],
        "notebooks": [
            "jupyter>=1.0.0",
            "jupyterlab>=4.0.0",
            "ipywidgets>=8.0.0",
        ],
        "aer": [
            "qiskit-aer>=0.13.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "h2-vqe=src.cli:main",
        ],
    },
)
