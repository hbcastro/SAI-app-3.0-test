<<<<<<< HEAD
Padrão de Projeto - Inteligência Industrial IHM.
==============================

Este repositório contém a estrutura básica a ser seguida em projetos de
ciência dos dados na inteligência industrial.

Após clonar, remova o diretório `.git`. Inicie o versionamento git do projeto
imediatamente em seguida por meio de `git init`.


Organização de Projeto
------------


```
root
├── data  
│   ├── external  -> Dados não críticos ao pipeline mas úteis para o projeto  
│   ├── interim   -> Dados intermediários  
│   ├── processed -> Dados finais para modelagem  
│   └── raw       -> Fonte de dados iniciais e IMUTÁVEIS
|
├── docs -> Documentações de código, projeto, metadados e afins  
|
├── Makefile -> Makefiles para automação e registro de comandos manuais  
|
├── models -> Arquivos de modelos treinados, escalonadores e afins  
|
├── notebooks -> Jupyter notebooks. Convenção de nomeação é um número (para  ordenação) as iniciais do criados e uma descrição curta delimitada, como  `1.0-gl-initial-data-exploration`.  
|
├── reports -> Saídas dos estágios finais do pipeline, como métricas e gráficos.
│   ├── features -> Salvar lista de features e seu feature importance
│   ├── figures -> Salvar gráfico de predição, matriz de confusão...
│   └── metrics -> Salvar métricas de avaliação de modelos, como acurácia, MAE, MSE...
|
├── README.md  
│  
└── src -> Armazena .py de estágios DVC e código base  
    │  
    ├── \_\_init\_\_.py -> Torna src um módulo python  
    │  
    └── utils -> Armazena código base  
        │  
        ├── data -> Funções/classes para processamento de dados  
        │  
        ├── features -> Funções/classes para engenharia de features  
        │  
        ├── models -> Funções/classes para treinamento e inferência de modelos  
        │  
        ├── evaluation -> Funções/classes para avaliação de modelos, dados, artefatos, etc.  
        │  
        └── visualization -> Funções/classes para visualização  
```
=======
# SAI-app-3.0-test
Repository for testing SAI App 3.0.
>>>>>>> f2c8c62c6fbb66bb502cbed19cb3bbe4009ff5d9
