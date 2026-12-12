# Changed from LeanModels/DFloat11 4577338 by WeightLab (2026): version, author, url, licence, description, and the
# tests package left out (NOTICE, CHANGELOG.md).
from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name='dfloat11',
    version='0.5.0+weightlab.2',
    description='WeightLab\'s continuation of LeanModels/DFloat11: lossless DFloat11 models on the GPU, with a faster decoder',
    long_description=long_description,
    long_description_content_type='text/markdown',
    author='Tianyi Zhang; WeightLab modifications by Arnau Ferrerons Manich',
    url='https://github.com/WeightLab/dfloat11-weightlab',
    license='Apache-2.0',
    packages=find_packages(exclude=['tests', 'tests.*']),
    package_data={
        "dfloat11": ['decode.ptx'],
    },
    include_package_data=True,
    install_requires=[
        'accelerate',
        'dahuffman==0.4.2',
        'huggingface-hub',
        'safetensors',
        'transformers',
        'tqdm',
    ],
    extras_require={
        'cuda11': ['cupy-cuda11x'],
        'cuda12': ['cupy-cuda12x'],
    },
    python_requires='>=3.9',
)
