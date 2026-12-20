https://github.com/ed-donner/llm_engineering?tab=readme-ov-file# Machine- and Deep Learning resources

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT) [![PR's Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg?style=flat)](http://makeapullrequest.com) 

Machine and AI/deep learning and data analysis resources. Please, [contribute and get in touch](CONTRIBUTING.md)! See [MDmisc notes](https://github.com/mdozmorov/MDmisc_notes) for other programming and genomics-related notes.

# Table of content

<!-- START doctoc generated TOC please keep comment here to allow auto update -->
<!-- DON'T EDIT THIS SECTION, INSTEAD RE-RUN doctoc TO UPDATE -->


- [Cheatsheets](#cheatsheets)
- [Awesome Deep Learning](#awesome-deep-learning)
  - [Keras, Tensorflow](#keras-tensorflow)
  - [PyTorch](#pytorch)
  - [JAX](#jax)
  - [Graph Neural Networks](#graph-neural-networks)
  - [Transformers](#transformers)
  - [DL Books](#dl-books)
  - [DL Courses & Tutorials](#dl-courses--tutorials)
  - [DL Videos](#dl-videos)
  - [DL Papers](#dl-papers)
    - [DL Genomics](#dl-genomics)
  - [DL Tools](#dl-tools)
    - [Auto ML](#auto-ml)
    - [DL models](#dl-models)
    - [DL projects](#dl-projects)
      - [Language models](#language-models)
      - [Audio, music, voice](#audio-music-voice)
      - [Image, video, vision](#image-video-vision)
  - [DL Misc](#dl-misc)
- [Awesome Machine learning](#awesome-machine-learning)
  - [ML Books](#ml-books)
  - [ML Courses & Tutorials](#ml-courses--tutorials)
  - [ML Videos](#ml-videos)
  - [ML Papers](#ml-papers)
  - [ML Tools](#ml-tools)
  - [ML Misc](#ml-misc)

<!-- END doctoc generated TOC please keep comment here to allow auto update -->


# Cheatsheets

- [Artificial-intelligence](https://github.com/Niraj-Lunavat/Artificial-intelligence) - Awesome AI Learning with +100 AI Cheat-Sheets, Free online Books, Top Courses, Best Videos and Lectures, Papers, Tutorials, +99 Researchers, Premium Websites, +121 Datasets, Conferences, Frameworks, Tools

- [Over 200 of the Best Machine Learning, NLP, and Python Tutorials — 2018 Edition](https://medium.com/machine-learning-in-practice/over-200-of-the-best-machine-learning-nlp-and-python-tutorials-2018-edition-dd8cf53cb7dc), [Source](https://twitter.com/iamtrask/status/1318464483883470849?s=20)

- [101 Machine Learning Algorithms for Data Science with Cheat Sheets](https://blog.datasciencedojo.com/machine-learning-algorithms/) - Brief description and R/Python examples of algorithms, categorized into several categories: classification, regression, neural networks, anomaly detection, dimensionality reduction, ensemble learning, clusterint, association rule analysis, regularization

- [cheatsheets-ai](https://github.com/kailashahirwar/cheatsheets-ai) - Essential Cheat Sheets for deep learning and machine learning researchers

- [Claude Code for Babies](https://gexijin.github.io/vibe/) - 15-minute tutorials for Claude Code, a powerful AI for coding, research, & more

- [Data Science Cheatsheet](https://github.com/ml874/Data-Science-Cheatsheet) - Data Science and ML Cheat Sheet, by Maverick Lin. [Source](https://www.datasciencecentral.com/profiles/blogs/new-data-science-cheat-sheet)

- [Data Science Cheatsheet](https://github.com/aaronwangy/Data-Science-Cheatsheet) - A helpful 4-page data science cheatsheet to assist with exam reviews, interview prep, and anything in-between

- [ChatGPT Secret Tricks Cheat Sheet - 50 Power Commands!](ChatGPT50.md), [source](https://www.reddit.com/r/PromptEngineering/comments/1pifidh/chatgpt_secret_tricks_cheat_sheet_50_power/)

- [Gemini CLI Tips & Tricks](https://github.com/addyosmani/gemini-cli-tips) - over 30 pro-tips for effectively using Gemini CLI for agentic coding

- [Machine Learning Cheatsheet](https://ml-cheatsheet.readthedocs.io/en/latest/) - Brief visual explanations of machine learning concepts with diagrams, code examples and links to resources for learning more. 

- [machine-learning-cheat-sheet](https://github.com/soulmachine/machine-learning-cheat-sheet) - 30-page MachineLearning cheat sheet with classical equations & diagrams, [Tweet by Kirk Borne](https://twitter.com/KirkDBorne/status/1199688188958330882?s=20)

- [ml_cheatsheet](https://github.com/remicnrd/ml_cheatsheet) - A 5-pages only Machine Learning cheatsheet focusing on the most popular algorithms under the hood. [Online version](https://remicnrd.github.io./the-machine-learning-cheatsheet/)

- [stanford-cs-229-machine-learning](https://github.com/afshinea/stanford-cs-229-machine-learning) - VIP cheatsheets for Stanford's CS 229 Machine Learning. [Online version](https://stanford.edu/~shervine/teaching/cs-229/)

- [Machine Learning 101](https://t.co/IgQLSdmuYI?amp=1) - Machine and deep learning overview in 100 slides, or [35-min video](https://www.youtube.com/watch?v=X4I9QmcSEYo) by [Jason Mayers](http://www.jasonmayes.com/). [Tweet](https://twitter.com/iamtrask/status/1327537017891282947?s=20)

- [Mathematics-for-ML](https://github.com/dair-ai/Mathematics-for-ML) - A collection of resources to learn mathematics for machine learning. Linka to books, videos.

- [Here are 450 Ivy League courses you can take online right now for free](https://www.freecodecamp.org/news/ivy-league-free-online-courses-a0d7ae675869/) blog post by Dhawal Shah with links to free courses in Computer Science, Data Science, Programming, Humanities, Business, Art & Design, Science, Social Sciences, Health & Medicine, Engineering, Mathematics, Education & Teaching, and Personal Development

- [TOP 10 GitHub Repositories for Data Science](https://www.analyticsvidhya.com/blog/2022/01/top-10-github-repositories-for-data-science/) by Analysics Vidhya (Ayushi Gupta)

- [machine-learning-resource](https://github.com/crazyhottommy/machine-learning-resource) - Machine- and deep learning notes by Ming Tang

# Awesome Deep Learning

- [ai-collection](https://github.com/ai-collection/ai-collection) - The Generative AI Landscape - A Collection of Awesome Generative AI Applications

- [Awesome Deep Learning](https://github.com/ChristosChristofidis/awesome-deep-learning) - A curated list of awesome Deep Learning tutorials, projects and communities

- [Awesome - Most Cited Deep Learning Papers](https://github.com/terryum/awesome-deep-learning-papers) - the most cited deep learning papers

- [awesome-computer-vision](https://github.com/jbhuang0604/awesome-computer-vision) - A curated list of awesome computer vision resources

- [awesome-kan](https://github.com/mintisan/awesome-kan) - A comprehensive collection of KAN(Kolmogorov-Arnold Network)-related resources, including libraries, projects, tutorials, papers, and more, for researchers and developers in the Kolmogorov-Arnold Network field.

- [awesome-llm-apps](https://github.com/Shubhamsaboo/awesome-llm-apps) - Collection of awesome LLM apps with AI Agents and RAG using OpenAI, Anthropic, Gemini and opensource models.

- [awesome-local-ai](https://github.com/janhq/awesome-local-ai) - An awesome repository of local AI tools

- [AI and DeepRL](https://github.com/smc77/DeepRL) - source code, links and other learning materials related to Artificial Intelligence, especially focused on Deep Reinforcement Learning

- [THE NEURAL NETWORK ZOO](https://www.asimovinstitute.org/neural-network-zoo/) - infographics of different neural network architectures, explanation of each, references to the original papers

- [Over 150 of the Best Machine Learning, NLP, and Python Tutorials](https://medium.com/machine-learning-in-practice/over-150-of-the-best-machine-learning-nlp-and-python-tutorials-ive-found-ffce2939bd78#hn), [Tweet by Andrew Trask](https://twitter.com/iamtrask/status/1289658159972270080?s=20)

## Keras, Tensorflow

- [Deep learning with R](https://www.manning.com/books/deep-learning-with-r) by François Chollet (the creator of Keras) with J. J. Allaire (the founder of RStudio and the author of the R interfaces to Keras and TensorFlow), [R notebooks](https://github.com/jjallaire/deep-learning-with-r-notebooks), [Python notebooks](https://github.com/fchollet/deep-learning-with-python-notebooks)

- [Deep Learning with Keras and TensorFlow in R Workflow](https://community.rstudio.com/t/deep-learning-with-keras-and-tensorflow-in-r-workflow-rstudio-conf-2020/49099) by Brad Boehmke. [GutHub repo](https://github.com/rstudio-conf-2020/dl-keras-tf) with Rmd files for data download, code examples, lectures.

- [dlaicourse](https://github.com/lmoroney/dlaicourse) - Deep learning course, TensorFlow, Jupyter notebooks, by Laurence Moroney, Google

- [easy-tensorflow](https://github.com/easy-tensorflow/easy-tensorflow) - Simple and comprehensive tutorials in TensorFlow, by Jahandar Jahanipour. [Online version](http://www.easy-tensorflow.com/)

- [handson-ml3](https://github.com/ageron/handson-ml3) - A series of Jupyter notebooks that walk you through the fundamentals of Machine Learning and Deep Learning in Python using Scikit-Learn, Keras and TensorFlow 2. Example code and solutions for the [Hands-on Machine Learning with Scikit-Learn, Keras and TensorFlow](https://www.oreilly.com/library/view/hands-on-machine-learning/9781492032632/) book by Aurélien Géron. Run on Google Colab

- [Learn TensorFlow for Deep Learning: Zero to Mastery book](https://dev.mrdbourke.com/tensorflow-deep-learning/) - All course materials for the Zero to Mastery Deep Learning with TensorFlow course. [GitHub](https://github.com/mrdbourke/tensorflow-deep-learning/), [Video 1](https://www.youtube.com/watch?v=tpCFfeUEGs8) 10h15m, [Video 2](https://www.youtube.com/watch?v=ZUKz4125WNI) 4h.

- [Introduction to Deep Learning](https://pythonprogramming.net/introduction-deep-learning-python-tensorflow-keras/) - Deep Learning basics with Python, TensorFlow and Keras. Several posts, each ncludes video, text and code tutorial

- [image_classification_keras_tf](https://github.com/ShirinG/image_classification_keras_tf) - Workshop material for Image Classification & Natural Language Processing with Python, Keras and TensorFlow, by [Shirin Glander](https://github.com/ShirinG)

- [keras-workshop](https://github.com/MangoTheCat/keras-workshop) - Keras R workshop, by Doug Ashton. slides, simple examples

- [Machine Learning with TensorFlow](https://www.manning.com/books/machine-learning-with-tensorflow) and [TensorFlow-Book](https://github.com/BinRoot/TensorFlow-Book) - GitHub with the source code

- [Machine Learning Foundations](https://www.youtube.com/playlist?list=PLOU2XLYxmsII9mzQ-Xxug4l2o04JBrkLV) - Machine Learning Foundations is a free training course where you’ll learn the fundamentals of building machine learned models using TensorFlow with Laurence Moroney. Computer vision-focused 

- [Tensorflow-101](https://github.com/sjchoi86/Tensorflow-101) - Tensorflow Tutorials using Jupyter Notebook with data

- [TensorFlow-Course](https://github.com/open-source-for-science/TensorFlow-Course) - Simple and ready-to-use tutorials for TensorFlow. Step-by-step instructions with screenshots. By Amirsina Torfi

- [TensorFlow-Examples](https://github.com/aymericdamien/TensorFlow-Examples) - TensorFlow Tutorial and Examples for Beginners with Latest APIs, by Aymeric Damien

- [TensorFlow-LiveLessons](https://github.com/the-deep-learners/TensorFlow-LiveLessons) - "Deep Learning with TensorFlow" LiveLessons, Jupyter notebooks, by Jon Krohn

- [TensorFlow 2.0 Complete Course - Python Neural Networks for Beginners](https://youtu.be/tPYj3fFJGjk) - 7 hours of walk-through programming with Tim Ruscica. Links to Google Colaboratory Notebooks are in the description

- [Text Classification with TensorFlow](https://youtu.be/VtRLrQ3Ev-U) - Python TensorFlow for Machine Learning – Neural Network Text Classification Tutorial, by Kylie Ying. 1h 54m

- [useR! 2020: Deep Learning with Keras and TensorFlow (S. Elsinghorst), tutorial](https://youtu.be/uBISMeExoqk) 2h 07m video, and the GitLab repo [keras_tutorial_user2020](https://gitlab.com/ShirinG/keras_tutorial_user2020)

- [Workshop-R-Tensorflow-Scientific-Computing](https://github.com/philbowsher/Workshop-R-Tensorflow-Scientific-Computing) - Workshop R for Deep Learning with Tensorflow with Applications in Research & Scientific Computing


## PyTorch

- [Awesome-Pytorch-list](https://github.com/bharathgs/Awesome-pytorch-list) - A comprehensive list of pytorch related content on github,such as different models,implementations,helper libraries, tutorials etc. [Tweet](https://twitter.com/omarsar0/status/1344007449506885639?s=20)

- [DEEP LEARNING with PyTorch](https://atcold.github.io/pytorch-Deep-Learning/) by Yann LeCun & Alfredo Canziani. Videos, transcripts, slides, practicals. [YouTube playlist](https://www.youtube.com/playlist?list=PLLHTzKZzVU9eaEyErdV26ikyolxOsz6mq)

- [Learn PyTorch for Deep Learning: Zero to Mastery book](https://www.learnpytorch.io/) - Materials for the Learn PyTorch for Deep Learning: Zero to Mastery course. [GitHub](https://github.com/mrdbourke/pytorch-deep-learning/), [Video](https://www.youtube.com/watch?v=Z_ikDlimN6A) 25h36m

- [pytorch-tutorial](https://github.com/yunjey/pytorch-tutorial) - PyTorch Tutorial for Deep Learning Researchers. Basic, Intermediate, and Advanced code examples, by Yunjey Choi

- [PyTorch for Deep Learning & Machine Learning – Full Course](https://youtu.be/V_xro1bcAuA) - video course, 25 hours. [GitHub](https://github.com/mrdbourke/pytorch-deep-learning)

- [the-incredible-pytorch](https://github.com/ritchieng/the-incredible-pytorch) - The Incredible PyTorch: a curated list of tutorials, papers, projects, communities and more relating to PyTorch.

- [tutorials](https://github.com/pytorch/tutorials) - official PyTorch tutorials, with videos. [Website](https://pytorch.org/tutorials/)

- [udlbook](https://github.com/udlbook/udlbook) - Understanding Deep Learning - Simon J.D. Prince. Jupyter notebooks with comments, slides, figures. Need to be cloned.

- [Zero to GANs](https://jovian.ai/learn/deep-learning-with-pytorch-zero-to-gans) - PyTorch, video course and Jupyter notebooks

## JAX

JAX is a combination of Automatic Differentiation and XLA (Accelerated Linear ALgebra). XLA is a compiler developed by Google to work on TPU units. Jax has Numpy as its higher layer of abstraction, and works the same way on CPU, GPU, and TPU (much faster). 

- [awesome-jax](https://github.com/n2cholas/awesome-jax) - JAX - A curated list of resources

- [JAX](https://github.com/yvrjsharma/JAX) - Jupyter (Colab) notebooks introducing JAX basic (jit, vmap, pmap, grad, and other) and advanced concepts, by [@yvrjsharma](https://github.com/yvrjsharma)

## Graph Neural Networks

- [PyG](https://www.pyg.org/) - a PyTorch library for Graph Neural Networks. [Documentation](https://pytorch-geometric.readthedocs.io/).

- [CS224W: Machine Learning with Graphs](https://www.youtube.com/playlist?list=PLoROMvodv4rPLKxIpqhjhPgdQy7imNkDn) - Youtube playlist with course videos, by Jure Leskovec. Main concepts and deep neural networks training on graphs. [Course website](https://web.stanford.edu/class/cs224w/)

- [Convolutional Neural Networks on Graphs with Fast Localized Spectral Filtering](https://github.com/mdeff/cnn_graph) - CNN framework for graph learning.

- [Deep Learning on Graphs](https://web.njit.edu/~ym329/dlg_book/) book by Yao Ma and Jiliang Tang. Basics, methods, applications, and more. English and Chinese versions. [Tweet](https://twitter.com/omarsar0/status/1495783472228716551?s=20&t=1dQPuanBrvUUlP_g-Uo9jQ)

- [GNNPapers](https://github.com/thunlp/GNNPapers) - Must-read papers on graph neural networks (GNN). [Tweet](https://twitter.com/omarsar0/status/1368167852763717641?s=20)

- [GNNs-Recipe](https://github.com/dair-ai/GNNs-Recipe) - A recipe to study Graph Neural Networks (GNNs), by [omarsar](https://github.com/omarsar)

- [Graph-Neural-Networks-in-Life-Sciences](https://github.com/dglai/Graph-Neural-Networks-in-Life-Sciences) - five-section tutorial (Jupyter notebooks) on Graph Neural Networks in Life Sciences

- [GraphGym](https://snap.stanford.edu/gnn-design/) - Design Space for Graph Neural Networks, Platform for designing and evaluating Graph Neural Networks (GNN). [GitHub](https://github.com/snap-stanford/graphgym), [Paper](https://arxiv.org/abs/2011.08843)

- [GraphSAGE](https://github.com/williamleif/GraphSAGE) - Representation learning on large graphs using stochastic graph convolutions. Learning on node attributes. Tensorflow implementation, PyTorch available. [Project website](https://snap.stanford.edu/graphsage/), [Paper](https://arxiv.org/abs/1706.02216)

## Transformers

- [transformers](https://github.com/huggingface/transformers) - Transformers: State-of-the-art Machine Learning for Pytorch, TensorFlow, and JAX.

- [Treasure-of-Transformers](https://github.com/ashishpatel26/Treasure-of-Transformers) - Awesome Treasure of Transformers Models for Natural Language processing contains papers, videos, blogs, official repo along with colab Notebooks.

- Vaswani, Ashish, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Łukasz Kaiser, and Illia Polosukhin. “[Attention Is All You Need](https://arxiv.org/abs/1706.03762v5),” arXiv:1706.03762, 6 Dec 2017 - Transformer paper. [Illustrated Guide to Transformers Neural Network: A step by step explanation](https://youtu.be/4Bdc55j80l8) - 15 min video. [The Annotated Transformer](http://nlp.seas.harvard.edu/2018/04/03/attention.html) - PyTorch implementation of the original transformer paper. [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) - blog post by Jay Alammar explaining Transformer architecture. [Tweet](https://twitter.com/iScienceLuvr/status/1471032149100797954?s=20) - best resources to learn Transformers

## DL Books

- [influential-cs-books](https://github.com/cs-books/influential-cs-books) - Most influential books on Computer Science/programming

- [Deep Learning Interviews book](https://www.interviews.ai/) by Shlomo Kashani. Hundreds of fully solved job interview questions from a wide range of key topics in AI. [GitHub](https://github.com/BoltzmannEntropy/interviews.ai) repo has link to free PDF.

- [Deep Learning for Molecules and Materials](https://whitead.github.io/dmol-book/intro.html), [Tweet](https://twitter.com/thedataprof/status/1427667925436039170?s=20)

- [The Deep Learning textbook](https://www.deeplearningbook.org/) by Ian Goodfellow, Yoshua Bengio and Aaron Courville. Includes lectures in `.key` and `.pdf` formats, [videos discussing different chapters](https://www.youtube.com/channel/UCF9O8Vj-FEbRDA5DcDGz-Pg/videos). https://www.deeplearningbook.org/

- [The Math Behind Artificial Intelligence: A Guide to AI Foundations [Full Book]](https://www.freecodecamp.org/news/the-math-behind-artificial-intelligence-book/) - Free book teaching the math behind AI with plain English explanations and Python code examples. [GitHub](http://github.com/tiagomonteiro0715/The-Math-Behind-Artificial-Intelligence-A-Guide-to-AI-Foundations)

- [Fundamentals-of-Deep-Learning-Book](https://github.com/darksigma/Fundamentals-of-Deep-Learning-Book) - Python code companion to the O'Reilly "[Fundamentals of Deep Learning](http://shop.oreilly.com/product/0636920039709.do)" book

- [Dive into Deep Learning](https://d2l.ai/) - An interactive deep learning book with code, math, and discussions, based on [MXNet](https://mxnet.apache.org/), useful as general learning material. https://d2l.ai/

- [Grokking-Deep-Learning](https://github.com/iamtrask/Grokking-Deep-Learning) - Python code for the "[Grokking Deep Learning](https://www.manning.com/books/grokking-deep-learning)" book by Andrew Trask 

- [neural-networks-and-deep-learning](https://github.com/mnielsen/neural-networks-and-deep-learning) - Code samples for "[Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/)" book. Python/Theano examples, theory, and practice of deep learning by Michael Nielsen

- [python-machine-learning-book](https://github.com/rasbt/python-machine-learning-book-3rd-edition) - "Python Machine Learning (3rd Ed.) Code Repository" book by Sebastian Raschka, iPython notebooks

- [reinforcement-learning-an-introduction](https://github.com/ShangtongZhang/reinforcement-learning-an-introduction) - Python code for Sutton & Barto's book "[Reinforcement Learning: An Introduction (2nd Edition)](http://incompleteideas.net/book/the-book-2nd.html)"

- [The Matrix Calculus You Need For Deep Learning](http://parrt.cs.usfca.edu/doc/matrix-calculus/index.html) paper by Terence Parr and Jeremy Howard

- [Algorithms for Convex Optimization](https://convex-optimization.github.io), by Nisheeth K. Vishnoi. [PDF](https://convex-optimization.github.io/ACO-v1.pdf), [Tweet](https://twitter.com/NisheethVishnoi/status/1300487896894443521?s=20) 

- [what_are_embeddings](https://github.com/veekaybee/what_are_embeddings) - A deep dive into embeddings starting from fundamentals, online and PDF.

## DL Courses & Tutorials

- [courses](https://github.com/SkalskiP/courses) - a curated collection of links to various courses and resources about Artificial Intelligence (AI).

- [NYU-DLFL22](https://atcold.github.io/NYU-DLFL22/) - NYU Deep Learning Fall 2022, by Alfredo Canziani & Yann LeCun. Videos, slides, Jupyter notebooks. Links to previous material. [GitHub](https://github.com/Atcold/NYU-DLFL22), [Youtube](https://www.youtube.com/@alfcnz/videos).

- [AI-For-Beginners](https://microsoft.github.io/AI-For-Beginners/) - 12 Weeks, 24 Lessons, AI for All! PyTorch, Keras/Tensorflow, notebooks. Computer vision, natural language processing, extras. [GitHub](https://github.com/microsoft/AI-For-Beginners)

- [The Ultimate FREE Machine Learning Study Plan](https://github.com/python-engineer/ml-study-plan) - A complete study plan to become a Machine Learning Engineer with links to all FREE resources. 

- [dive-into-machine-learning](https://github.com/hangtwenty/dive-into-machine-learning) - Dive into Machine Learning with Python Jupyter notebook and scikit-learn! Links to many resources

- [ml-road-map](https://github.com/loganthorneloe/ml-road-map) - The most streamlined road map to learn ML for free. Links to free resources covering topics from general programming to language models.

- [The Matrix Calculus You Need For Deep Learning](https://explained.ai/matrix-calculus/) by Terence Parr and Jeremy Howard.

- [CS231n](http://cs231n.stanford.edu/schedule.html) - Convolutional Neural Networks for Visual Recognition course, by Fei-Fei Li, Ranjay Krishna, Danfei Xu, at Stanford. Lecture slides, additional material, Colab notebooks. [GitHub](https://github.com/cs231n/cs231n.github.io)

- [t81_558_deep_learning](https://github.com/jeffheaton/t81_558_deep_learning) - Washington University (in St. Louis) Course T81-558: Applications of Deep Neural Networks, by Jeff Heaton. [Youtube](https://www.youtube.com/playlist?list=PLjy4p-07OYzulelvJ5KVaT2pDlxivl_BN). 2025 edition: [GitHub](https://github.com/jeffheaton/app_deep_learning), [Youtube playlist](https://www.youtube.com/playlist?list=PLjy4p-07OYzuy_lHcRW8lPTLPTTOmUpmi)

- [CS685: Advanced Natural Language Processing](https://www.youtube.com/playlist?list=PLWnsVgP6CzadmQX6qevbar3_vDBioWHJL), [Tweet](https://twitter.com/omarsar0/status/1384214802214526984?s=20)

- [2020 - 2021: Machine-Learning / Deep-Learning / AI -Tutorials](https://github.com/TarrySingh/Artificial-Intelligence-Deep-Learning-Machine-Learning-Tutorials) - A comprehensive list of Deep Learning / Artificial Intelligence and Machine Learning tutorials - rapidly expanding into areas of AI/Deep Learning / Machine Vision / NLP and industry specific areas such as Climate / Energy, Automotives, Retail, Pharma, Medicine, Healthcare, Policy, Ethics and more

- [MIT 6.874 Computational Systems Biology: Deep Learning in the Life Sciences](https://mit6874.github.io/) - machine/deep learning, genomics, systems biology MIT course, Spring 2020. Taught by David Gifford, Manolis Kellis, Sachit Dinesh Saksena, Corban Swain, Timothy Fei Truong Jr. Lecture videos, slides, reading references. [GitHub repo](https://github.com/mit6874/mit6874.github.io)

- [Colah's blog, articles on neural networks, visualization](https://colah.github.io/) - Illustrated and highly informative posts on types of neural networks and their applications by Christopher Olah

- [Introduction to Deep Learning course, D2L, Berkeley STAT 157](https://courses.d2l.ai/berkeley-stat-157/index.html),  [Jupyter notebooks](https://courses.d2l.ai/berkeley-stat-157/syllabus.html), [GitHub repository with slides and notebooks](https://github.com/d2l-ai/berkeley-stat-157), [Video course](https://www.youtube.com/playlist?list=PLZSO_6-bSqHQHBCoGaObUljoXAyyqhpFW)
    - [d2l.ai](https://d2l.ai) - Dive into Deep Learning: An interactive deep learning book with code, math, and discussions, based on the NumPy interface, [Jupyter notebooks](https://github.com/d2l-ai/d2l-en)
    - [Mathematics for Deep Learning, d2l.ai](https://d2l.ai/chapter_appendix-mathematics-for-deep-learning/index.html) - systematic deep learning math, linear algebra and matrix operations, eigendecomposition, single- and multivariable calculus, integral calculus, maximum likelihood and optimization, statistics (random variables, distributions, naive Bayes), information theory

- [OxML-GenAI](https://github.com/pcpp94/OxML-GenAI) - material from Oxford ML Generative AI course

- [Practical Deep Learning for Coders, v3](http://course.fast.ai/index.html) - FAST.AI main course. [Introduction to Machine Learning for Coders](http://course18.fast.ai/ml) - another course by Jeremy Howard, with videos

- [Step-by-step guides to learn Applied Machine Learning](https://machinelearningmastery.com/start-here/) - Machine Learning Mastery web site aggregating structured posts for beginner and intermediate machine learning users, deep learning

- [Stanford Computer Science courses CS221/229/230](https://stanford.edu/~shervine/teaching/cs-221/) ― Several GitBook-formatted courses on Artificial Intelligence, machine learnint, deep learning

- [Machine Learning courses by Thorsten Joachims](https://www.cs.cornell.edu/people/tj/) - Thorsten Joachims' home page with links to courses and more. CS4780/CS5780 Machine Learning for Intelligent Systems, CS6780 Advanced Machine Learning, and more. Videos and slides

- [Machine and deep learning courses by Google](https://ai.google/education) - a collection of Google Developers courses

- [Azure Machine Learning Python SDK notebooks](https://github.com/Azure/MachineLearningNotebooks) - Python notebooks with ML and deep learning examples with Azure Machine Learning Python SDK, Microsoft

- [generative-ai-for-beginners](https://github.com/microsoft/generative-ai-for-beginners) - 18 Lessons, Get Started Building with Generative AI. Azure platform, Python-based, with videos

- [Deep Learning in Computer Vision](https://www.cs.ryerson.ca/~kosta/CP8309-F2018/index.html) with Prof. Kosta Derpanis (Ryerson University)

- [DeepLearningProject](https://github.com/Spandan-Madan/DeepLearningProject) - An in-depth machine learning tutorial introducing readers to a whole machine learning pipeline from scratch, by Spandan Madan,Visual Computing Group, Harvard University. Python

- [homemade-machine-learning](https://github.com/trekhleb/homemade-machine-learning) - Python examples of popular machine learning algorithms with interactive Jupyter demos and math being explained, by Oleksii Trekhleb. [Medium blog post](https://medium.com/datadriveninvestor/homemade-machine-learning-in-python-ed77c4d6e25b)

- [nn-from-scratch](https://github.com/dennybritz/nn-from-scratch) - Implementing a Neural Network from Scratch – An Introduction, by Denny Britz. [Notes](http://www.wildml.com/2015/09/implementing-a-neural-network-from-scratch/)

- [Practical_DL](https://github.com/yandexdataschool/Practical_DL) - Deep learning course, Python notebooks, PDF lectures, videos. DL course co-developed by YSDA, HSE and Skoltech

- [stat453-deep-learning-ss20](https://github.com/rasbt/stat453-deep-learning-ss20) - Intro to Deep Learning, UW-Madison (Spring 2020) by Sebastian Raschka, videos

- [stat479-machine-learning-fs19](https://github.com/rasbt/stat479-machine-learning-fs19) - Course material for STAT 479: Machine Learning (FS 2019) taught by Sebastian Raschka at University Wisconsin-Madison, pdf slides

- [stat479-deep-learning-ss19](https://github.com/rasbt/stat479-deep-learning-ss19) - Course material for STAT 479: Deep Learning (SS 2019) taught by Sebastian Raschka at University Wisconsin-Madison, pdf slides

- [UvA deep learning tutorials](https://uvadlc-notebooks.readthedocs.io/en/latest/) - upyter notebook tutorials for teaching the Deep Learning Course at the University of Amsterdam (MSc AI), Fall 2022/Spring 2022. PyTorch, JAX. [GitHub](https://github.com/phlippe/uvadlc_notebooks), [YouTube](https://www.youtube.com/playlist?list=PLdlPlO1QhMiAkedeu0aJixfkknLRxk1nA)

## DL Videos

- [Stanford CME295, Transformers and LLMs](https://cme295.stanford.edu/syllabus/), lectures from 2025: [Transformers](https://www.youtube.com/watch?v=Ub3GoFaUcds), [Transformer-Based Models](https://www.youtube.com/watch?v=yT84Y5zCnaA), [LLMs](https://www.youtube.com/watch?v=Q5baLehv5So), [Training](https://www.youtube.com/watch?v=VlA_jt_3Qc4), [Tuning](https://www.youtube.com/watch?v=PmW_TMQ3l0I), [Reasoning](https://www.youtube.com/watch?v=k5Fh-UgTuCo), [Agentic LLMs](https://www.youtube.com/watch?v=h-7S6HNq0Vg), [LLM Evaluation](https://www.youtube.com/watch?v=8fNP4N46RRo), [Recap & Trends](https://www.youtube.com/watch?v=Q86qzJ1K1Ss)

- [Harvard CS50 (2026)](https://www.youtube.com/watch?v=gmuTjeQUbTM) – Full Computer Science University Course, 24h. [Course website](https://cs50.harvard.edu/x/)

- [ML-YouTube-Courses](https://github.com/dair-ai/ML-YouTube-Courses) - A repository to index and organize the latest machine learning courses found on YouTube. [Tweet](https://twitter.com/omarsar0/status/1458048207200657408?s=20&t=3Z19BX54dyaa_bScwRFEJQ)

- [Applied Deep Learning](https://www.youtube.com/playlist?list=PLoEMreTa9CNmuxQeIKWaz7AVFd_ZeAcy4) playlist, short course lectures by Maziar Raissi. [GitHub](https://github.com/maziarraissi/Applied-Deep-Learning). 

- [3blue1brown Neural Networks playlist](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi), and [other 3blue1brown playlists](https://www.youtube.com/c/3blue1brown/playlists) 

- [MIT Introduction to Deep Learning | 6.S191](https://www.youtube.com/watch?v=njKP3FqW3Sk&list=PLtBw6njQRU-rwp5__7C0oIVt26ZgjG9NI) - MIT video course by Alexander Amini, Ava Soleimani, and guests. Dense and informative \~45min lectures covering various topics of deep learning. [introtodeeplearning.com](http://introtodeeplearning.com/) - course web site with slides, video, and other material. [GitHub](https://github.com/aamini/introtodeeplearning)

- [Deep Learning Crash Course for Beginner](https://youtu.be/VyWAvY2CF9c) - a 1h 25m overview of deep learning techniques, highly informative narrative by Jason Dsouza

- Series of eight video lectures on the math of machine learning by Tinnam Ganesh. "Elements of Neural Networks & Deep Learning", [Part1,2,3](https://gigadom.in/2019/01/10/my-presentations-on-elements-of-neural-networks-deep-learning-part123/), [Parts 4,5](https://gigadom.in/2019/01/15/my-presentations-on-elements-of-neural-networks-deep-learning-parts-45/), [Parts 6,7,8](https://gigadom.in/2019/01/20/my-presentations-on-elements-of-neural-networks-deep-learning-parts-678/)

- [Coursera Neural Networks for Machine Learning — Geoffrey Hinton](https://www.youtube.com/playlist?list=PLoRl3Ht4JOcdU872GhiYWf6jwrk_SNhz9) - Video course of short lectures introducing theoretical foundations of machine learning

- [Introduction to Deep Learning course, D2L, Berkeley STAT 157, video lectures](https://www.youtube.com/playlist?list=PLZSO_6-bSqHQHBCoGaObUljoXAyyqhpFW) by Alex Smola. Accompanies the https://d2l.ai/ book

- [Machine Learning & Deep Learning Fundamentals, by DeepLizard](https://www.youtube.com/playlist?list=PLZbbT5o_s2xq7LwI2y8_QtvuXZedL6tQU) - information-dense short videos about fundamentals and math behind neural networks. [Blog posts](https://deeplizard.com/learn/video/gZmobeGL0Yg)

- [Brandon Rohrer's YouTube channel](https://www.youtube.com/user/BrandonRohrer) - short videos about basics of deep learning and neural networks

- [Undergraduate machine learning at UBC 2012](https://www.youtube.com/playlist?list=PLE6Wd9FR--Ecf_5nCbnSQMHqORpiChfJf&feature=view_all) by Nando de Freitas. [Slides](http://www.cs.ubc.ca/~nando/340-2012/lectures.php)

 - [Deep learning at Oxford 2015](https://www.youtube.com/playlist?list=PLE6Wd9FR--EfW8dtjAuPoTuPcqmOV53Fu) by Nando de Freitas. [Slides](https://www.cs.ox.ac.uk/people/nando.defreitas/machinelearning/)

- [Undergraduate machine learning at UBC 2012](https://www.youtube.com/playlist?list=PLE6Wd9FR--Ecf_5nCbnSQMHqORpiChfJf&feature=view_all) by Nando de Freitas. [Slides](http://www.cs.ubc.ca/~nando/340-2012/lectures.php)

 - [Deep learning at Oxford 2015](https://www.youtube.com/playlist?list=PLE6Wd9FR--EfW8dtjAuPoTuPcqmOV53Fu) by Nando de Freitas. [Slides](https://www.cs.ox.ac.uk/people/nando.defreitas/machinelearning/)

- [Heroes of Deep Learning, Interviews](https://www.youtube.com/playlist?list=PLfsVAYSMwsksjfpy8P2t_I52mugGeA5gR) by Andrew Ng. 

- [Advanced Deep Learning & Reinforcement Learning](https://www.youtube.com/playlist?list=PLqYmG7hTraZDNJre23vqCGIVpfZ_K2RZs) - a video-course on deep RL taught at @UCL by DeepMind researchers

- [Weights & Biases video and code tutorials](https://www.wandb.com/tutorials) - Short videos and text with Python code for individual topics, by Lukas Biewald. [GitHub repo](https://github.com/lukas/ml-class) with code. [Weights & Biases Youtube channel](https://www.youtube.com/channel/UCBp3w4DCEC64FZr4k9ROxig)

- [UCL Course on Reinforcement Learning](http://davidsilver.uk/teaching/) by David Silver. Slides and video lectures

- [Deep Reinforcement Learning: CS 285 Fall 2020](https://www.youtube.com/playlist?list=PL_iWQOsE6TfURIIhCrlt-wj9ByIVpbfGc) - Lectures for UC Berkeley CS 285: Deep Reinforcement Learning.

## DL Papers

- [DeepLIFT](https://github.com/kundajelab/deeplift) (Deep Learning Important FeaTures) - selecting important input features by decomposing the output prediction by backpropagating the contributions of all neurons in the network to every feature of the input. Multipliers quantify the contribution of delta x to delta t divided by delta t and conform with the chain rule. Separate positive and negative multipliers/contributions. Rescale rule to deal with nonlinearities and saturations. RevealCancel rule. Previous methods include perturbation, backpropagation (saliency maps, guided backpropagation, integrated gradients), Grad-CAM, and Guided CAM. Explains the difference in output from a reference output in terms of the difference of the input from a reference input. Connection to Shapley values. Examples include performance in digit classification and DNA motif analysis. [Slides](https://docs.google.com/file/d/0B15F_QN41VQXSXRFMzgtS01UOU0/edit?filetype=mspresentation&resourcekey=0-4orZ6gxh1_bYx7pGzgn4gA). [Video tutorial](https://youtube.com/playlist?list=PLJLjQOkqSRTP3cLB2cOOi_bQFw6KPGKML&si=mZTBAs5TI30uqabl). <details>
  <summary>Paper</summary>
  Shrikumar, Avanti, Peyton Greenside, and Anshul Kundaje. “Learning Important Features through Propagating Activation Differences.” In <i>Proceedings of the 34th International Conference on Machine Learning</i>, edited by Doina Precup and Yee Whye Teh, 70:3145–3153. Proceedings of Machine Learning Research. PMLR, 2017. <a href="https://proceedings.mlr.press/v70/shrikumar17a.html">https://proceedings.mlr.press/v70/shrikumar17a.html</a>.
</details>

- [Model Context Protocol](https://github.com/security-pride/MCP_Landscape) - analysis of MCP ecosystem, architecture (host, client, server), adoption (Table 1), servers (Table 2), security issues (Table 3) and recommendations. <details>
  <summary>Paper</summary>
  Hou, Xinyi, Yanjie Zhao, Shenao Wang, and Haoyu Wang. “Model Context Protocol (MCP): Landscape, Security Threats, and Future Research Directions.” ACM Transactions on Software Engineering and Methodology 35, no. 10 (2026): 1–37. https://doi.org/10.1145/3796519.
</details>

- [Paper2Agent](https://github.com/jmiao24/Paper2Agent) - converting papers into agents by constructing a model context protocol (MCP) server (Paper2Skill, Paper2MCP). Implemented with Claude Code. Outperforms [Biomni](https://biomni.stanford.edu/). [AlphaGenome](https://github.com/google-deepmind/alphagenome) agent for variant analysis, 22 MCP tools. [Scanpy](https://github.com/scverse/scanpy) agent for single-cell analysis, 7 tools. [TISSUE](https://github.com/sunericd/TISSUE) (Transcript Imputation with Spatial Single-cell Uncertainty Estimation) agent. Tested on 100 papers. Agents can be hosted at https://huggingface.co/spaces. [GitHub](https://github.com/jmiao24/Paper2Agent) explaining how parts play together. [Online paper2agent.ai](https://paper2agent.ai/live). <details>
  <summary>Paper</summary>
  Miao, Jiacheng, Joe R. Davis, Yaohui Zhang, Jonathan K. Pritchard, and James Zou. “Reimagining Research Papers as Interactive and Reliable AI Agents.” Nature, ahead of print, September 16, 2026. https://doi.org/10.1038/s41586-026-11044-y.
</details>

- <a id="hnet">[HNet](https://github.com/goombalab/hnet)</a> - Hierarchical network (U-net-inspired, tokenization-free architecture for end-to-end sequencing modeling. Raw data processed by encoder (SSM, Mamba-2 layers, downsampled, passed through the main network (Transformer layers, can itself be an H-net), and upsampled by a decoder (a smoothing module and an upsampler). Novel dynamic chunking (a routing module for boundary prediction and a downsampler module retaining those boundaries). Dynamically predicts chunking boundaries as spots where the embeddings of nearby tokens diverge, and those boundaries are selected for processing. Careful sequence of projection and normalization, adjustment of optimization parameters for each layer, regularization, other techniques for hierarchical sequence modeling and training. Outperforms MambaByte, LlamaByte, SpaceByte and its modifications (HellaSwag, high computational efficiency. [HuggingFace](https://huggingface.co/cartesia-ai). <details>
  <summary>Paper</summary>
  Hwang, Sukjun, Brandon Wang, and Albert Gu. “Dynamic Chunking for End-to-End Hierarchical Sequence Modeling.” arXiv:2507.07955. Preprint, arXiv, July 15, 2025. https://doi.org/10.48550/arXiv.2507.07955.
</details>

- [Vision Transformer](https://github.com/google-research/vision_transformer) - pure transformer applied to sequences of 16x16 image patches. Architecture experiments. [GitHub](https://github.com/google-research/vision_transformer) references other papers about visual transformers. <details>
  <summary>Paper</summary>
  Dosovitskiy, Alexey, Lucas Beyer, Alexander Kolesnikov, et al. “An Image Is Worth 16x16 Words: Transformers for Image Recognition at Scale.” arXiv:2010.11929. Preprint, arXiv, June 3, 2021. https://doi.org/10.48550/arXiv.2010.11929.
</details>

- [annotated_deep_learning_paper_implementations](https://github.com/labmlai/annotated_deep_learning_paper_implementations) - a collection of simple PyTorch implementations of neural networks and related algorithms, with explanations. Jupyter notebooks. [Website](https://nn.labml.ai/) rendering 

- [best_AI_papers_2022](https://github.com/louisfb01/best_AI_papers_2022) - A curated list of the latest breakthroughs in AI (in 2022) by release date with a clear video explanation, link to a more in-depth article, and code.

- [DeepMind Research](https://github.com/deepmind/deepmind-research) - implementations and illustrative code to accompany DeepMind publications. Jupyter notebooks and data, list of projects

- Lee, Benjamin D, Anthony Gitter, Casey S Greene, Sebastian Raschka, Finlay Maguire, Alexander J Titus, Michael D Kessler, et al. “[Ten Quick Tips for Deep Learning in Biology](https://arxiv.org/abs/2105.14372).” ArXiv 29 May 2021 - 1. Use appropriate method; 2. Establish baseline; 3. Train reproducibly; 4. Know your data; 5. Select sensible architecture; 6. Optimize hyperparameters; 7. Mitigate overfitting; 8. Maximize interpretability; 9. Avoid over-interpretation; 10. Prioritize research ethics. Summary in Figure 1. References. [Latest version](https://benjamin-lee.github.io/deep-rules/)

- [Sebastian Ruder](https://ruder.io/), “[An Overview of Gradient Descent Optimization Algorithms](http://arxiv.org/abs/1609.04747).” June 15, 2017 - Gradient descent optimization algorithm review, by . Definitions, intuitive progression of algorithm improvements. Gradient descent variants: Batch, Stochastic, Mini-batch. Gradient descent algorithme: Momentum, Nesterov accelerated gradient, Adagrad, Adadelta, RMSprop, Adam, AdaMax, Nadam. Visualizattion. Parallel implementations. 

- [eugeneyan/applied-ml](https://github.com/eugeneyan/applied-ml) - Papers & tech blogs by companies sharing their work on data science & machine learning in production.

- [2020: A Year Full of Amazing AI papers- A Review](https://github.com/louisfb01/Best_AI_paper_2020) - A curated list of the latest breakthroughs in AI by release date with a clear video explanation, link to a more in-depth article, and code

- [awesome-deepbio](https://github.com/gokceneraslan/awesome-deepbio) - A curated list of awesome deep learning publications in the field of computational biology

- [Deep Learning Papers Reading Roadmap](https://github.com/floodsung/Deep-Learning-Papers-Reading-Roadmap) - Deep Learning papers reading roadmap for anyone who are eager to learn this amazing tech!

- [Papers with code](https://paperswithcode.com) - Systematic collection of machine- and deep learning papers with code, [State-of-the-art](https://paperswithcode.com/sota), [Methods](https://paperswithcode.com/methods), [Datasets](https://paperswithcode.com/datasets)

- [Deep_learning_examples](https://github.com/lykaust15/Deep_learning_examples) - Examples of using deep learning in Bioinformatics. [Deep Learning in Bioinformatics](https://doi.org/10.1093/bib/bbw068)

- [deep_learning_papers](https://github.com/pimentel/deep_learning_papers) - A place to collect papers that are related to deep learning and computational biology, by Harold Pimentel

- [Deep-Learning-Papers-Reading-Roadmap](https://github.com/songrotek/Deep-Learning-Papers-Reading-Roadmap) - Deep Learning papers reading roadmap for anyone who are eager to learn this amazing tech!

- [deeplearning-biology](https://github.com/hussius/deeplearning-biology) - A list of papers on deep learning implementations in biology

- [Machine-learning-for-proteins](https://github.com/yangkky/Machine-learning-for-proteins) - List of papers about machine learning for proteins

- [Key Papers in Deep Reinforcement Learning](https://spinningup.openai.com/en/latest/spinningup/keypapers.html),  [Twitter](https://twitter.com/strnr/status/1110172093155627008?s=03)

- [LeCun, Bengio, and Hinton, “Deep Learning.”](https://www.nature.com/articles/nature14539) - Classical deep learning review. Areas of application, historical development, principles of supervised learning, stochastic gradient descent (Figure 1 - illustration of forward and backpropagation, with equations), convolutional neural networks for image recognition and in other areas, language processing, recurrent neural networks, LSTMs

- [Vincent et al., “Extracting and Composing Robust Features with Denoising Autoencoders.”](https://www.cs.toronto.edu/~larocheh/publications/icml-2008-denoising-autoencoders.pdf) - Denoising autoencoder paper, statistical formulations

- [Schmidhuber, “Deep Learning in Neural Networks.”](https://www.sciencedirect.com/science/article/abs/pii/S0893608014002135) - Deep overview of deep learning history. Year-by-year description of types of DL, approaches, algorithmic (backpropagation) improvements, problems, and solutions

- [Scientific-LLM-Survey](https://github.com/HICAI-ZJU/Scientific-LLM-Survey) - Scientific Large Language Models: A Survey on Biological & Chemical Domains

- [TextGrad](https://github.com/zou-group/textgrad) - text (prompt) optimization by backpropagating LLM-generated feedback. Each AI system is transformed into a computational graph where components exchange text, code, and images through complex (not necessarily differentiable) functions. TextGrad generates feedback in the form of text to guide the modifications of unstructured variables in a system - textual gradient descent analogy. Tested on LeetCode Hard, Google-proof Question Answering (GPQA), Massive Multitask Language Understanding (MMLU), MathVista, ScienceQA, GSM8k datasets. Outperforms Reflexion, OPRO, DSPy. <details>
  <summary>Paper</summary>
  Yuksekgonul, Mert, Federico Bianchi, Joseph Boen, Sheng Liu, Pan Lu, Zhi Huang, Carlos Guestrin, and James Zou. “Optimizing Generative AI by Backpropagating Language Model Feedback.” Nature 639, no. 8055 (March 20, 2025): 609–16. https://doi.org/10.1038/s41586-025-08661-4.
</details>

### DL Genomics


- [CARBON](https://huggingface.co/collections/HuggingFaceBio/carbon) - generative DNA language model, decoder only, non-overlapping 6-mer  (empirical choice) tokenization, 3B and 8B parameters (393kbp and 786kbp windows). Differences from standard LLM approaches. Transformer architecture (Llama3 based) with normalization, positon embedding, grouped query attention (32 Query heads with 4 or 8 Key-Value groups), annotation-aware data curation to avoid low-complexity repetitive genome, cross-entropy and factorized nucleotide supervision objective function (probabilistic matching of 6-mer sequences), builds on GENERator-v2 ideas. [Training data](https://huggingface.co/datasets/HuggingFaceBio/carbon-pretraining-corpus) - GENERator (under 100kbp length, best performing) and OpenGenome2 (Evo2 data, transcript level, procaryotic). Evaluated on ClinVar coding and noncoding variants, BRCA2 mutagenesis, TrainGym Mendelian noncoding variants, sequence-level perturbation tasks. Genomic-NIAH (Needle In A Haystack) and RULER benchmark methodologies. CARBON-3B performs on par with Evo2-7B. [Carbon-A: Finding genes in known and unknown genomes. 1.2B parameter encoder with bidirectional attention, protein-coding regions.](https://huggingface.co/blog/HuggingFaceBio/carbon-annotator-genbank-genome-annotation) <details>
  <summary>Paper</summary>
  Carbon: Decoding the Language of Life. Loubna Ben Allal, Qiuyi Li, Maurizio Fiusco, Lewis Tunstall, Kashif Rasul, Ed Beeching, Dana Aubakirova, Carlos Patiño, Thibaud Frere, Anton Lozhkov, Georgia Channing, Thomas Wolf, Diego di Bernardo, Leandro von Werra. bioRxiv 2026.05.22.727119; doi: https://doi.org/10.64898/2026.05.22.727119
</details>

- [GENERator](https://github.com/GenerTeam/GENERator) - generative genomic foundation model (transformer decoder), context length 98k nucleotides, pretrained on 386bn nucleotides of eucaryotic DNA. 6-mer tokenization performs best. Tested on Variant Effect Prediction task (ClinVar), various genomics benchmark tasks. <details>
  <summary>Paper</summary>
  Wu, Wei, Qiuyi Li, Yuanyuan Zhang, et al. “GENERator: A Long-Context Generative Genomic Foundation Model.” arXiv:2502.07272. Preprint, arXiv, January 31, 2026. https://doi.org/10.48550/arXiv.2502.07272.
</details>

- [Biomni](https://biomni.stanford.edu/) - biomedical AI agent for research. 150 tools for  warious analyses, 59 databases, 105 software.  The environment component (E1) and the agent component (A1) to use the environment (built using [CodeAct](https://github.com/xingyaoww/code-act)). Benchmarked on Humanity's last exam (HLE), LAB-Bench, ourperforms 6 baselines (base LLM, coding agent, literature agent). Tested on 8 biomedical benchmarks (genetics, genomics, microbiology, pharmacology, clinical medicine), details of each. [GitHub](https://github.com/snap-stanford/biomni). <details>
  <summary>Paper</summary>
  Huang K, Zhang S, Wang H, Qu Y, Lu Y, Roohani Y, Li R, Qiu L, Li G, Zhang J, Yin D, Marwaha S, Carter JN, Zhou X, Wheeler M, Bernstein JA, Wang M, He P, Zhou J, Snyder M, Cong L, Regev A, Leskovec J. Biomni: A General-Purpose Biomedical AI Agent. bioRxiv [Preprint]. 2025 Jun 2:2025.05.30.656746. doi: 10.1101/2025.05.30.656746. PMID: 40501924; PMCID: PMC12157518.
</details>

- **dnaHNet** - the [HNet](#hnet) architecture specifically tuned for DNA end-to-end tokenizer-free modeling. Differentiable dynamic chunking mechanism, balancing compression with predictive accuracy. Outperforms StripedHyena2, Evo2. Evaluated on protein variant efects (MaveDB), Gene essentiality (DEG), Genomic structure interpretation (NCBI). Computationally efficient, scales well. <details>
  <summary>Paper</summary>
  Shah, Arnav, Junzhe Li, Parsa Idehpour, et al. “dnaHNet: A Scalable and Hierarchical Foundation Model for Genomic Sequence Learning.” Version 3. Preprint, arXiv, 2026. https://doi.org/10.48550/ARXIV.2602.10603.
</details>

- [VoxTell](https://github.com/MIC-DKFZ/VoxTell) - text-guided 3D image segmentation (CT, MRI, PET). nnU-Net framework, ResEncL encoder for vision, Qwen3-Embedding-4B encoder for text, cross-modal integration via a two-layer MLP. Repeated image-text integration through the decoding hierarchy. Loss function promoting this integration. Tested on 158 public datasets with over 62K volumetric scans (Appendix B). Outperforms TotalSegmentator, BioMedParse, Text3dSAM, SegVol, SAT on zero-shot segmentation performance and cross-modality and unseen concept generalization, Mask2Former and MaskFormed on ablation study. <details>
  <summary>Paper</summary>
  Rokuss, Maximilian, Moritz Langenberg, Yannick Kirchhoff, et al. “VoxTell: Free-Text Promptable Universal 3D Medical Image Segmentation.” Version 1. Preprint, arXiv, 2025. https://doi.org/10.48550/ARXIV.2511.11450.
</details>

- [EVO 2](https://github.com/arcinstitute/evo2) - generative model trained on 9.3 trillion DNA bases across all domains of life ([OpenGenome2](https://huggingface.co/datasets/arcinstitute/opengenome2) dataset with non-redundant nucleotide sequence data). StripedHyena 2 architecture, convolutional multi-hybrid architecture, operators arranged in a striped pattern. IM token context window with single-nucleotide resolution. 7B and 40B parameters versions. Predicts the functional impact of genetic variation on protein, RNA, organismal fitness, regulatory motifs. Zero-shot performance better than other models (AlphaMissense, ESM-1b, GPN-MSA). Sparse autoencoders to interpret what the model learns. Inference mode to generate epigenomic structure. [EvoMech](https://arcinstitute.org/tools/evo/evo-mech-interp) - mechanical interpretability visualizer, predicted features for various genomes. [Evo designer](https://arcinstitute.org/tools/evo/evo-designer) - DNA generation from nucleotides and specific prompts or score a sequence's entropy. Models on [Huggingface](https://huggingface.co/arcinstitute). <details>
  <summary>Paper</summary>
  Brixi, Garyk, Matthew G. Durrant, Jerome Ku, et al. “Genome Modeling and Design across All Domains of Life with Evo 2.” Preprint, Genomics, February 21, 2025. https://doi.org/10.1101/2025.02.18.638918.
</details>

- [AlphaGenome](https://deepmind.google.com/science/alphagenome/) - DNA deep learning model with 1Mb input to predict base-level genomic tracks (gene expression, transcription initiation, chromatin accessibility, histone modifications, TF binding, Hi-C contact maps, splice sites). 1Mb input partitioned into 131kb overlapping sequences, U-net-style design (encoder-transformer-decoder, rotary position embedding). Trained on ENCODE, GTEx, 4D Nucleome, FANTOM5. Outperforms nearly all models (Enformer, Borzoi, Pangolin, SpliceAI, DeltaSplice, others). Implemented using JAX and Haiku, pseudocode for main methods steps. [API](https://github.com/google-deepmind/alphagenome), [Google Deepmind blog](https://deepmind.google/discover/blog/alphagenome-ai-for-better-understanding-the-genome/). <details>
  <summary>Paper</summary>
  Avsec, Žiga, Natasha Latysheva, Jun Cheng, et al. “Advancing Regulatory Variant Effect Prediction with AlphaGenome.” Nature 649, no. 8099 (2026): 1206–18. https://doi.org/10.1038/s41586-025-10014-0.
</details>

- [Chai-2](https://github.com/chaidiscovery/chai-lab) model for antibody development. Compared with AlphaProteo, RFDiffusion. Tested on IL7R, InsulinR, PD-L1, PDGFb, TNFa, experimental validation. Target-specific and cross-reactive proteins. <details>
<summary>Paper</summary> 
  Chai Discovery, Jacques Boitreaud, Jack Dent, Matthew McPartlon, Joshua Meier, Vinicius Reis, Alex Rogozhonikov, and Kevin Wu. “Chai-1: Decoding the Molecular Interactions of Life.” BioRxiv, 2024, 2024–10. https://doi.org/10.1101/2024.10.10.615955
</details>

- [Evo](https://github.com/evo-design/evo) - foundational model for sequence prediction (mutational effect, activity of regulatory DNA, gene essentiality) and generation (CRISPR-Cas complexes, transposons). Striped Hyena-based architecture using 29 Hyena layers, 3 rotary position embedding, over 131K single-nucleotide token window. Pretrained on the OpenGenome dataset with more than 80K bacterial and archaeal genomes, millions of phage and plasmid sequences, viruses excluded. Compared Transformer, Mamba, Hyena, StripedHyena architectures. <details>
  <summary>Paper</summary>
  Nguyen, Eric, Michael Poli, Matthew G Durrant, Brian Kang, Dhruva Katrekar, David B Li, Liam J Bartie, et al. “Sequence Modeling and Design from Molecular to Genome Scale with Evo,” 2024. https://www.science.org/doi/10.1126/science.ado9336
</details>

- Review or genome Language Models (gLMs) using the transformer architecture. Intro about deep learning in genomics, references. DNA tokenization approaches (one-hot, k-mer (overlapping and not), byte-pair encoding). Masked Language Modeling (MLM), Autoregressive Language Modeling (ALM), State Space Models (SSM). The Hyena layer and the Mamba layer. Description of individual models: SATORI (self-attention-based model to detect regulatory element interactions), Enformer, Borzoi, C.Origami, DNABERT (-XL, -2), the Nucleotide transformer, GENA-LM, GPN, HyenaDNA, Evo (Striped Hyena), summarized in Table 1. Benchmarking datasets, the BEND benchmarking paper shows gLMs do not consistently outperform supervised baselines. Limitations - not accounting for long-range interactions, cell type specificity, high computing cost. Interpretability approaches - attention scores, attention flow, rollout, SHAP. Excellent supplementary texts describing the attention mechanisms, each model (SSM, Hyena), add-and-norm layers, skip connections, fully connected layers, encoder-decoder interplay. Supplementary Table S1 - an in-depth summary of all models. Supplementary figures - schematic representation. <details>
  <summary>Paper</summary>
  Consens, Micaela E., Cameron Dufault, Michael Wainberg, Duncan Forster, Mehran Karimzadeh, Hani Goodarzi, Fabian J. Theis, Alan Moses, and Bo Wang. “Transformers and Genome Language Models.” Nature Machine Intelligence 7, no. 3 (March 13, 2025): 346–62. https://doi.org/10.1038/s42256-025-01007-9.
</details>

- [genomicsnotebook](https://github.com/microsoft/genomicsnotebook) - Genomics Data Analysis with Jupyter Notebooks on Azure.

- [LLM-for-genomics-training](https://github.com/raphaelmourad/LLM-for-genomics-training) - Tutorial on large language models for genomics

- [Machine Learning for Genomics](https://github.com/ML4GLand) - ML4GLand is a community for that develops and maintains tools (primarily in Python) for genomics sequence based machine learning.

- [SEQUOIA](https://sequoia.stanford.edu/) - a linearized transformer model for gene expression prediction from pathology slides. Uses UNI (foundational model for slides), compared with ResNet50. Compared with tRNAsformer, HE2RNA. Trained on 7584 tumor samples across 16 cancer types (TCGA), validated on independent cohorts (CPTAC, Tempus). BRCA shows best performance, the model predicts the risk of breast cancer recurrence. About 15K out of 20K genes can be predicted, well-known signature genes are predicted best. Detected 272 genes significantly associated with recurrence. Predicts spatially-specific gene expression. Python, [GitHub](https://github.com/gevaertlab/sequoia-pub). <details>
  <summary>Paper</summary>
  Pizurica, Marija. “Digital Profiling of Gene Expression from Histology Images with Linearized Attention.” Nature Communications, 2024.
</details>

- [MAMBA](https://github.com/state-spaces/mamba) original paper. Selective state space models (SSMs), integrated into a simple architecture without attention or MLP blocks. Performance improves with longer sequence length, up to million tokens. Detailed theory. Compared with H3, Gated MLP architectures. Outperforms other models on language tasks, DNA modeling, audio modeling and generation, fast. <details>
  <summary>Paper</summary>
  Gu, Albert, and Tri Dao. “Mamba: Linear-Time Sequence Modeling with Selective State Spaces.” arXiv, May 31, 2024. https://doi.org/10.48550/arXiv.2312.00752.
</details>

- [HyenaDNA](https://github.com/HazyResearch/hyena-dna) - a genomic foundation model with context lengths of up to 1M tokens at the single nucleotide-level. A Hyena operator (long convolutions and element-wise gate layers). Pretrained on the human reference genome to predict next token, masked tokens. Scales sub-quadratically. Tested on GenomicBenchmarks dataset (classification, prediction), compared with DNABERT, Nucleotide Transformer. <details>
  <summary>Paper</summary>
  Nguyen, Eric, Michael Poli, Marjan Faizi, Armin W Thomas, Callum Birch Sykes, Michael Wornow, Aman Patel, et al. “HyenaDNA: Long-Range Genomic Sequence Modeling at Single Nucleotide Resolution,” https://arxiv.org/abs/2306.15794
</details>

- [Hyena](https://github.com/HazyResearch/safari) original paper. Replaces attention with long convolutions and data-controlled gating. The Hyena operator definition as a recurrence of long convolution and multiplicative element-wise gating of the (projected) input, Figure 1.1. Excels on long sequences (8192 tokens), compared with FlashAttention. Theory, prior work on state-space models. <details>
  <summary>Paper</summary>
  Poli, Michael, Stefano Massaroli, Eric Nguyen, Daniel Y. Fu, Tri Dao, Stephen Baccus, Yoshua Bengio, Stefano Ermon, and Christopher Ré. “Hyena Hierarchy: Towards Larger Convolutional Language Models.” arXiv, April 19, 2023. https://doi.org/10.48550/arXiv.2302.10866.
</details>

- Avsec, Žiga, Vikram Agarwal, Daniel Visentin, Joseph R. Ledsam, Agnieszka Grabska-Barwinska, Kyle R. Taylor, Yannis Assael, John Jumper, Pushmeet Kohli, and David R. Kelley. “[Effective Gene Expression Prediction from Sequence by Integrating Long-Range Interactions](https://doi.org/10.1038/s41592-021-01252-x).” Nature Methods, (October 2021) - [Enformer](https://github.com/deepmind/deepmind-research/tree/master/enformer) - a deep learning model (transformers) to predict epigenetic and gene expression profiles (128bp resolution) from human and mouse cell types using only the DNA sequence as input, incorporating information from up to 100 kb on either side of the target locus (200kb of input DNA sequence). Transformers, allow to increase the receptive field up to 100kb, in contrast to 20kb for Basenji2 or ExPecto. Significant increase in performance. Predictions using CAGE data. Improves variant effect prediction on eQTL data. Excellent transformer description.

- Foundation models in bioinformatics, language, vision, graph, multimodel. Specific models, tools, briefly described, organized in categories (Figures, tables). Genes, proteomics, drug discovery, cell clustering, multi-omics integration. <details>
  <summary>Paper</summary>
  Guo, Fei, Renchu Guan, Yaohang Li, et al. “Foundation Models in Bioinformatics.” National Science Review 12, no. 4 (2025): nwaf028. https://doi.org/10.1093/nsr/nwaf028.
</details>

- Deep learning for genomics. Network architectures - CNN, RNN, autoencoders, hybrid architectures, transformer-based LLMs. Model interpretation - saliency maps, attention scores. Transfer, multitask, multi-view learning. Applications - prediction of gene expression, promoters, enhancers, splicing, DNA and RNA binding sites, mutation effect, subcellular locations. Proteins, structural classification, prediction, secondary, tertiary structure. <details>
  <summary>Paper</summary>
  Yue, Tianwei, Yuanxin Wang, Longxiang Zhang, et al. “Deep Learning for Genomics: A Concise Overview.” arXiv:1802.00810. Preprint, arXiv, October 4, 2023. https://doi.org/10.48550/arXiv.1802.00810.
</details>

- Greener, Joe G., Shaun M. Kandathil, Lewis Moffat, and David T. Jones. “[A Guide to Machine Learning for Biologists](https://doi.org/10.1038/s41580-021-00407-0).” Nature Reviews Molecular Cell Biology, September 13, 2021. - Introduction to machine/deep learning, focusing on biology applications. General terms, supervised/unsupervised learning, loss function, parameters and hyperparameters, training/validation/testing, overfitting, bias-variance tradeoff, Classification, regression, clustering, dimensionality reduction, neural networks (CNN, LSTM/RNN/transformers, autoencoders), network training, data leakage. Evaluation of machine learning reports. References on each topic.

- [Deep Review: Opportunities and obstacles for deep learning in biology and medicine](https://greenelab.github.io/deep-review/) - A collaboratively written review paper on deep learning, genomics, and precision medicine led by Casey Greene and many others

- [Deep Learning Genomics Primer](https://github.com/abidlabs/deep-learning-genomics-primer) - This tutorial is a supplement to the manuscript, [A Primer on Deep Learning in Genomics](https://www.nature.com/articles/s41588-018-0295-5) (Nature Genetics, 2018) by James Zou, Mikael Huss, Abubakar Abid, Pejman Mohammadi, Ali Torkamani & Amalio Telentil. Box 1 and 2 - concepts and definitions. Box 3 - online resources (cloud platforms, GPU services, software libraries, educational resources, more). Python tutorial on detecting DNA motifs.

- [Eraslan et al., “Deep Learning.”](https://www.nature.com/articles/s41576-019-0122-6) - Deep learning in genomics review. Big data description, evolution of machine learning into deep learning with the help of GPUs. Supervised learning - Four major classes of neural networks (fully connected, convolutional, recurrent and graph convolutional). Two unsupervised learning techniques, autoencoders and generative adversarial networks (GANs). From basic logistic regression to each network architecture illustrated on figures, theory descriptions, examples of applications in genomics. Transfer learning, model zoos, interpretation/feature importance.

- [Angermueller et al., “Deep Learning for Computational Biology.”](https://doi.org/10.15252/msb.20156651) - Review on machine learning, (epi)genomics examples. Supervised vs. unsupervised learning. Deep neural networks. Box 1 - network basics. Box 2 - convolutional NN. TOOLS: Caffe, Theano, Torch7, TensorFlow. Data preparation, model training and optimization

- [Min, Lee, and Yoon, “Deep Learning in Bioinformatics.”](https://academic.oup.com/bib/article/18/5/851/2562808) - Deep neural networks in bioinformatics. Overview of deep learning development, programming libraries, basic structure of neural networks, convolutional NNs, recurrent NNs. Table 4 - Omics applications, biomedical imaging, biomedical signal processing. References. [Code examples (Jupyter notebooks) of eight bioinformatics deep learning applications](https://github.com/lykaust15/Deep_learning_examples)

- [Zou et al., “A Primer on Deep Learning in Genomics.”](https://www.nature.com/articles/s41588-018-0295-5) - Deep learning in genomics overview (feed-forward, convolutional, recurrent) and a Python tutorial on detecting DNA motifs. Box 1 and 2 - concepts and definitions. Box 3 - online resources (cloud platforms, GPU services, software libraries, educational resources, more). [GitHub repo](https://github.com/abidlabs/deep-learning-genomics-primer) and [Colab notebook](https://colab.research.google.com/drive/17E4h5aAOioh5DiTo7MZg4hpL6Z_0FyWr) with Interactive tutorial to build a convolutional neural network to discover DNA-binding motifs

- [Pérez-Enciso, and Zingaretti. “A Guide for Using Deep Learning for Complex Trait Genomic Prediction.” Genes, 2019](https://doi.org/10.3390/genes10070553) - Deep learning for predicting phenotypes from genomics data. Deep learning basics, definitions

- [Sakellaropoulos, Theodore, Konstantinos Vougas, Sonali Narang, Filippos Koinis, Athanassios Kotsinas, Alexander Polyzos, Tyler J. Moss, et al. “A Deep Learning Framework for Predicting Response to Therapy in Cancer.” Cell Reports, December 2019](https://doi.org/10.1016/j.celrep.2019.11.017) - Drug response prediction from gene expression data. Deep Neural Network (DNN, H2O.ai framework) compared with Elastic Net, Random Forest. Trained on highly variable (by MAD) gene expression in 1001 cell lines and 251 drugs pharmacogenomic dataset (GDSC. CCLP) to predict IC50. Hyper-parameter optimization using 5-fold cross-validation and minimizing Mean Square Error. Batch correction between the datasets Tested on unseen patient cohorts (OCCAMS, MD Anderson, TCGA, Multiple Myeloma Consortium) to predict IC50 and test low, medium, high IC50 groups for survival differences. [RDS files data](https://genome.med.nyu.edu/public/tsirigoslab/deep-drug-response/), [R code](https://genome.med.nyu.edu/public/tsirigoslab/deep-drug-response/)

- [M. Jannesari, M. Habibzadeh, H. Aboulkheyr, P. Khosravi, O. Elemento, M. Totonchi, and I. Hajirasouliha. “Breast Cancer Histopathological Image Classification: A Deep Learning Approach.” In 2018 IEEE International Conference on Bioinformatics and Biomedicine (BIBM), 2018](https://doi.org/10.1109/BIBM.2018.8621307) - Breast cancer image classification. Data from [Stanford Tissue Microarray Database (TMAD)](https://tma.im/cgi-bin/home.pl) and [Breast Cancer Histopathological Database (BreakHis)](https://web.inf.ufpr.br/vri/databases/breast-cancer-histopathological-database-breakhis/), >6K images. Different variants of ResNet and Inception architectures. Data augmentation (resizing, rotation, cropping, flipping). Training details. Classification into malignant and benign, or into subtypes. Can handle images at different magnifications. ResNet performs better. [GitHub repository](https://github.com/MachineLearning4Work/DeepBreastCancer) includes crawler to get images

## DL Tools

- [Interactive_Tools](https://github.com/Machine-Learning-Tokyo/Interactive_Tools) - Interactive Tools for Machine Learning, Deep Learning and Math. Play with deep neural network in browser

- [ivy](https://github.com/unifyai/ivy) - The Unified Machine Learning Framework supporting JAX, TensorFlow, PyTorch, MXNet, and Numpy. Python module. [Documentation](https://lets-unify.ai/ivy/index.html)

- [keras](https://github.com/keras-team/keras) - Deep Learning for humans [http://keras.io/](http://keras.io/)

- [MXNet-Gluon-Style-Transfer](https://github.com/StacyYang/MXNet-Gluon-Style-Transfer) - neural artistic style transfer using MXNet. PyTorch and Torch implementations available

- [openai.com](https://openai.com) - GPT-3 Access Without the Wait (API access to GPT-3)

- [OpenCV](https://opencv.org/) - Open Source Computer Vision library. [GitHub](https://github.com/opencv/opencv), [opencv-python](https://github.com/opencv/opencv-python) - CPU-only OpenCV packages for Python. [Documentation](https://docs.opencv.org/4.x/index.html). [Video](https://youtu.be/Z846tkgl9-U) - 3h OpenCV crash course

- [pathology_learning](https://github.com/millett/pathology_learning) - Using traditional machine learning and deep learning methods to predict stuff from TCGA pathology slides

- [ruta](https://github.com/fdavidcl/ruta) - Unsupervised Deep Architechtures in R, autoencoders. Requires Keras and TensorFlow. [Book](https://ruta.software/)

- [tensor2tensor](https://github.com/tensorflow/tensor2tensor) - Library of deep learning models and datasets designed to make deep learning more accessible and accelerate ML research

- [Janggu](https://github.com/BIMSBbioinfo/janggu) - deep learning interface to genomic data (FASTA, BAM, BigWig, BED, GFF). Numpy-like Bioseq and Cover objects accessable by Keras. Includes model evaluation and interpretation features. [Pypi](https://pypi.org/project/janggu/), [Docs](https://janggu.readthedocs.io/en/latest/), [Janggu - Deep learning for genomics](https://www.biorxiv.org/content/10.1101/700450v2)

- [maui](https://github.com/bimsbbioinfo/maui) - Multi-omics Autoencoder Integration. Latent factors from different data types (stacked variational autoencoders), and their clustering, testing for association with survival. Tested vs. latent factors extracted using Multifactor Analysis (MFA) and iCluster+, on TCGA colorectal cancer RNA-seq, SNPs, CNVs. [Evaluation of Colorectal Cancer Subtypes and Cell Lines Using Deep Learning](https://www.life-science-alliance.org/content/2/6/e201900517)

- [Ludwig](http://ludwig.ai) is a toolbox built on top of TensorFlow that allows to train and test deep learning models without the need to write code. [GitHub](https://github.com/uber/ludwig)

- [Mask_RCNN](https://github.com/matterport/Mask_RCNN) - Mask R-CNN for object detection and instance segmentation on Keras and TensorFlow

- [PennAI](https://github.com/EpistasisLab/pennai) - AI-Driven Data Science, entry-level machine learning interface for non-experts. [A System for Accessible Artificial Intelligence](https://arxiv.org/abs/1705.00594)

### Auto ML

- [autokeras](https://github.com/keras-team/autokeras) - Keras-based AutoML library for deep learning. [Tutorials](https://autokeras.com/tutorial/overview/) for image/text/data classification/regression

- [ClearML](https://github.com/allegroai/clearml) - Auto-Magical Suite of tools (Python) to streamline your ML workflow Experiment Manager, MLOps and Data-Management. [Documentation](https://clear.ml/docs/latest/docs/), [Youtube channel](https://www.youtube.com/c/ClearML/videos)

- [nni](https://github.com/microsoft/nni/) - An open source AutoML toolkit for automate machine learning lifecycle, including feature engineering, neural architecture search, model compression and hyper-parameter tuning. [Documentation](https://nni.readthedocs.io/en/stable/)

- [TPOT](http://epistasislab.github.io/tpot/) - A Python Automated Machine Learning tool that optimizes machine learning pipelines using genetic programming. Simplified interface to many machine learning algorithms. [Scaling Tree-Based Automated Machine Learning to Biomedical Big Data with a Feature Set Selector](https://doi.org/10.1093/bioinformatics/btz470)

### DL models

- [PyTorch model zoos](https://pytorch.org/docs/stable/torchvision/models.html)

- [Keras model zoos](https://keras.io/applications/)

- [Tensorflow model zoos](https://github.com/tensorflow/models)

- [Kipoi](https://kipoi.org/) - a model zoo for genomics. Examples of transfer learning, predicting pathogenic variants, TFBSs. [Avsec et al., “The Kipoi Repository Accelerates Community Exchange and Reuse of Predictive Models for Genomics.”](https://www.nature.com/articles/s41587-019-0140-0), [GitHub repo](https://github.com/kipoi/kipoi) 

- [Caffe Model Zoo](http://caffe.berkeleyvision.org/model_zoo.html)

- [BERT](https://github.com/google-research/bert), Bidirectional Encoder Representations from Transformers, for natural language processing tasks. Model architecture, implemented using TensorFlow. Applications - Masked Language Model, next sentence prediction. Excels in several benchmarks. [Pretrained models and code](https://github.com/google-research/bert). See also [BioBert](https://github.com/dmis-lab/biobert)
    - Devlin, Jacob, Ming-Wei Chang, Kenton Lee, and Kristina Toutanova. “[BERT: Pre-Training of Deep Bidirectional Transformers for Language Understanding](https://arxiv.org/abs/1810.04805)”

- [DNABERT](https://github.com/jerryji1993/DNABERT) - pre-trained Bidirectional Encoder Representation from Transformers (BERT) model for DNA sequence, captures contextual information, 512bp window. Input - overlapping k-mer tokens (6-mer perform best). Architecture details (12 transformer encoder layers, learning rate increased then decreased, 120 epochs sufficient), comparison with RNN, CNN, Transformers. Outperforms DeePromoter, PromID, FPROM, FirstEF promoter prediction methods, DeepBind, DeepSEA, Basset, DeepSite, DanQ, DESSO on  on TFBS prediction. Pretrained on 10-510-long sequences, to predict missing nucleotides. Fine-tuned for promoter region prediction, transcription factor binding sites, splicing sites, genetic variants. visualization of learned attention patterns. [CLS] classification token at the beginning of sequence, [SEP] at the end. Visualization of attention scores. [Supplementary material](https://doi.org/10.1093/bioinformatics/btab083) contains detailed description of the model's architecture, input data, training, evaluation, various case scenarios, visualization. [Bringing BERT to the field](https://towardsdatascience.com/bringing-bert-to-the-field-how-to-predict-gene-expression-from-corn-dna-9287af91fcf8) blog post contains more details and links to transformer resources. <details>
  <summary>Paper</summary>
  Ji, Yanrong, Zhihan Zhou, Han Liu, and Ramana V Davuluri. “[DNABERT: Pre-Trained Bidirectional Encoder Representations from Transformers Model for DNA-Language in Genome](https://doi.org/10.1093/bioinformatics/btab083).” Bioinformatics, (August 9, 2021) 
</details>

- [TabPFN](https://github.com/PriorLabs/tabpfn-client) - the Tabular Prior-data Fitted Network, a tabular foundational model (generative transformer-based), outperforms other models, excels on small datasets but scalable, fast. Classification or regression problems Leverages in-context learning (ICL), generates a large corpus of synthetic tabular datasets (prior in Bayesian terms, approach based on structural causal models, SCMs) and then train a self-attention-based transformer neural network. Pre-training - predict masked targets of all synthetic datasets. Z-normalization of inputs. Sample-specific learning, feature-specific attention attending to features across samples, invariant to the order of samples and features. Tested on two benchmark datasets, AutoML benchmark and OpenML-CTR23, outperforms XGBoost, CatBoost, random forest. Approaches for interpretation. Python implementation. <details>
  <summary>Paper</summary>
  Hollmann, N., Müller, S., Purucker, L. et al. Accurate predictions on small data with a tabular foundation model. Nature 637, 319–326 (2025). https://doi.org/10.1038/s41586-024-08328-6
</details>

- [folding_tools](https://github.com/biolists/folding_tools) - a collection of protein folding tools

- [progressive_growing_of_gans](https://github.com/tkarras/progressive_growing_of_gans) - Progressive Growing of GANs for Improved Quality, Stability, and Variation — Official TensorFlow implementation of the ICLR 2018 paper

### DL projects

- [ai-collection](https://github.com/ai-collection/ai-collection) - A collection of generative AI applications, for text, code, image, video, audio, etc.

- [awesome-colab-notebooks](https://github.com/amrzv/awesome-colab-notebooks) - Collection of google colaboratory notebooks for fast and easy experiments

- [awesome-generative-ai](https://github.com/steven2358/awesome-generative-ai) - A curated list of modern Generative Artificial Intelligence projects and services.

- [DeepSearch](https://ds4sd.github.io/) - extracts and structures data from PDF documents in four steps: Parse, Interpret, Index, and Integrate. Parses tables, images, paragraphs, output in json. [deepsearch-toolkit](https://github.com/ds4sd/deepsearch-toolkit) - Python interface to the DeepSearch platform for new knowledge explorations and discoveries, [Documentation](https://ds4sd.github.io/deepsearch-toolkit/). 

- [bert-finetuning-catalyst](https://github.com/Yorko/bert-finetuning-catalyst) - Code for BERT classifier finetuning for multiclass text classification, code and video, by 
Yury Kashnitsky

- [Deeplearning-digital-pathology](https://github.com/zhaoxuanma/Deeplearning-digital-pathology) - Python code demonstrating image classification using Keras with Caffe or TensorFlow backend, image manipulation utilities

- [Weights & Biases Gallery of Curated machine learning reports](https://app.wandb.ai/gallery) - selected examples with code
- [Machine learning lessons and teaching projects designed for engineers](https://github.com/lukas/ml-class) - GitHub repo by Lukas Biewald, the founder of Weights and Biases. Code and video tutorials
- [Weights & Biases GitHub examples of deep learning projects](https://github.com/wandb/examples)

- [neuralart_tensorflow](https://github.com/ckmarkoh/neuralart_tensorflow) - Implementation of "A Neural Algorithm of Artistic Style" by Tensorflow

- [MyGirlGPT](https://github.com/Synthintel0/MyGirlGPT) - a personal AI girlfriend running on a local server. Telegram chatbot integration. Voice messages, photos. 

- [openai-cookbook](https://github.com/openai/openai-cookbook) - Examples and guides for using the [OpenAI](https://openai.com/) API. GPT-3, DALL-E2, other models.

- [practical-ml](https://github.com/eugenesiow/practical-ml) - Learn by experimenting on state-of-the-art machine learning models and algorithms with Jupyter Notebooks. Computer vision, NLP, speech, notebooks open in Colab.

- [NVIDIA Deep Learning Examples for Tensor Cores](https://github.com/NVIDIA/DeepLearningExamples) - This repository provides State-of-the-Art Deep Learning examples that are easy to train and deploy, achieving the best reproducible accuracy and performance with NVIDIA CUDA-X software stack running on NVIDIA Volta, Turing and Ampere GPUs.

### Language models

[ChatGPT](https://chatgpt.com/), [Gemini](https://gemini.google.com/app), [NotebookLM](https://notebooklm.google.com/), [Claude](https://claude.ai/new), [DeepSeek](https://chat.deepseek.com/), [Together.ai](https://chat.together.ai/), [Kimi](https://www.kimi.com/), [Qwen](https://chat.qwenlm.ai/), [Grok](https://grok.com/chat), [OpenRouter](https://openrouter.ai/), [Groq](https://groq.com/), [Storm](https://storm.genie.stanford.edu/), [[Perplexity.ai](https://www.perplexity.ai/), [Suna](https://github.com/kortix-ai/suna), [MiniMax](https://agent.minimax.io/), [Stackoverflow.ai](https://stackoverflow.ai/)

- [awesome-chatgpt](https://github.com/humanloop/awesome-chatgpt) - Curated list of awesome tools, demos, docs for ChatGPT and GPT-3

- [awesome-llm-courses](https://github.com/wikit-ai/awesome-llm-courses) - A curated list of awesome online courses about Large Langage Models (LLMs)

- [agenticSeek](https://github.com/Fosowl/agenticSeek) - A 100% local alternative to Manus AI, this voice-enabled AI assistant autonomously browses the web, writes code, and plans tasks while keeping all data on your device. Tailored for local reasoning models, it runs entirely on your hardware, ensuring complete privacy and zero cloud dependency.

- [chatbox](https://github.com/Bin-Huang/chatbox) - User-friendly Desktop Client App for AI Models/LLMs (GPT, Claude, Gemini, Ollama...)

- [chatgpt-clone](https://github.com/amrrs/chatgpt-clone) - Build Yo'own ChatGPT with OpenAI API & Gradio. A Python app for web browser intercage to ChatGPT.

- [DeepSeek-V3](https://github.com/deepseek-ai/DeepSeek-V3) - a strong Mixture-of-Experts (MoE) language model with 671B total parameters with 37B activated for each token. Excellent performance at a fraction of the cost. [Web chatbot](https://chat.deepseek.com/).

- [Emergent](https://app.emergent.sh/) - an LLM model for website/app creation. Uses Claude, ChatGPT, connects to GitHub

- [h2ogpt](https://github.com/h2oai/h2ogpt) - open-source GPT with document and image Q&A, 100% private chat, no data leaks, Apache 2.0 https://arxiv.org/pdf/2306.08161.pdf Live Demo: https://gpt.h2o.ai/

- [Hands-On-Large-Language-Models](https://github.com/HandsOnLLM/Hands-On-Large-Language-Models) - Official code repo for the O'Reilly Book - "[Hands-On Large Language Models](https://www.amazon.com/Hands-Large-Language-Models-Understanding/dp/1098150961)" by Jay Alammar and Maarten Grootendorst. PyTorch, Jupyter notebooks, can be opened in Google colab. 

- [litellm](https://github.com/BerriAI/litellm) - Python SDK, Proxy Server (LLM Gateway) to call 100+ LLM APIs in OpenAI format - [Bedrock, Azure, OpenAI, VertexAI, Cohere, Anthropic, Sagemaker, HuggingFace, Replicate, Groq]. [Docs](https://docs.litellm.ai/docs/)

- [llm-course](https://github.com/mlabonne/llm-course) - Course to get into Large Language Models (LLMs) with roadmaps and Colab notebooks.

- [llm_engineering](https://github.com/ed-donner/llm_engineering) - repo for the [Mastering AI and LLM Engineering](https://edwarddonner.com/2024/11/13/llm-engineering-resources/) course. Python, includes videos.

- [LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) - Implementing a ChatGPT-like LLM from scratch, step by step, the Python code for coding, pretraining, and finetuning a GPT-like LLM. By Sebastian Raschka. For the book [Build a Large Language Model (From Scratch)](https://www.manning.com/books/build-a-large-language-model-from-scratch).

- [LLMsPracticalGuide](https://github.com/Mooler0410/LLMsPracticalGuide) - A curated list of practical guide resources of LLMs (LLMs Tree, Examples, Papers)

- [lobe-chat](https://github.com/lobehub/lobe-chat) -  an open-source, modern-design AI chat framework. Supports Multi AI Providers( OpenAI / Claude 3 / Gemini / Ollama / Azure / DeepSeek), Knowledge Base (file upload / knowledge management / RAG ), Multi-Modals (Vision/TTS/Plugins/Artifacts). One-click FREE deployment of your private ChatGPT/ Claude application.

- [mlc-llm](https://github.com/mlc-ai/mlc-llm) - Enable everyone to develop, optimize and deploy AI models natively on everyone's devices. [Documentation](https://llm.mlc.ai/docs/)

- [nanoGPT](https://github.com/karpathy/nanoGPT) - The simplest, fastest repository for training/finetuning medium-sized GPTs.

- [ollama](https://github.com/jmorganca/ollama) - Get up and running with Llama 2 and other large language models locally.

- [openai-cookbook](https://github.com/openai/openai-cookbook) - Examples and guides for using the OpenAI API. [Rendered version](https://platform.openai.com/docs/introduction)

- [privateGPT](https://github.com/imartinez/privateGPT) - Interact privately with your documents using the power of GPT, 100% privately, no data leaks.

- [prompt-eng-interactive-tutorial](https://github.com/anthropics/prompt-eng-interactive-tutorial) - Anthropic's Interactive Prompt Engineering Tutorial

- [Qwen](https://github.com/QwenLM/Qwen) - LLM created by Alibaba Cloud. Transformer-based, lightweight but among top performers. [Website](https://qwenlm.github.io/)

- [Storm](https://storm.genie.stanford.edu/) - An LLM-powered knowledge curation system that researches a topic and generates a full-length report with citations. [GitHub](https://github.com/stanford-oval/storm)

### Audio, music, voice

- [abogen](https://github.com/denizsafak/abogen) - Generate audiobooks from EPUBs, PDFs and text with synchronized captions.

- [buzz](https://github.com/chidiwilliams/buzz) - Buzz transcribes and translates audio offline on your personal computer. Powered by OpenAI's Whisper.

- [ebook2audiobook](https://github.com/DrewThomasson/ebook2audiobook) - Convert ebooks to audiobooks with chapters and metadata using dynamic AI models and voice cloning. Supports 1,107+ languages!

- [ElevenReader](https://elevenreader.io/) - text to speech converter, for ebooks (EPUB), PDFs, text files. iOS and Android mobile apps.

- [Flow Music](https://www.flowmusic.app/) - Google’s AI-powered music creation platform for generation of full songs from prompts, creating AI music videos, remix/split audio, build music tools, and publish/share.

- [insanely-fast-whisper](https://github.com/Vaibhavs10/insanely-fast-whisper) - An opinionated CLI to transcribe Audio files w/ Whisper on-device! Powered by Transformers, Optimum & flash-attn. Transcribe 150 minutes (2.5 hours) of audio in less than 98 seconds - with OpenAI's Whisper Large v3. Blazingly fast transcription is now a reality!

- [Jukebox](https://github.com/openai/jukebox) - music generation neural network. Hierarchical Vector Quantised-Variational AutoEncoder (VQ-VAE) architecture, three separate temporal resolutions. Able to generate singing from lyrics, extend music examples. [Dhariwal et al., “Jukebox: A Generative Model for Music.”](https://arxiv.org/abs/2005.00341), [Blog post with examples of generated music](https://openai.com/blog/jukebox/)

- [june](https://github.com/mezbaul-h/june) - Local voice chatbot for engaging conversations, powered by Ollama, Hugging Face Transformers, and Coqui TTS Toolkit

- [Magenta](https://github.com/magenta/magenta) - Music and Art Generation with Machine Intelligence

- [MINIMAX](https://www.minimax.io/audio) - text-to-speech, music creation. Voice clone, voice design, noise removal.

- [OpenVoice](https://github.com/myshell-ai/OpenVoice) - voice cloning tool, transfer voice tones to pronounce different words, even in different language.

- [Real-Time-Voice-Cloning](https://github.com/CorentinJ/Real-Time-Voice-Cloning) - Clone a voice in 5 seconds to generate arbitrary speech in real-time. Learn voice characteristics from a short audio clip and perform text-to-speech conversion using this voice.

- [Project DeepSpeech](https://github.com/mozilla/DeepSpeech) - A TensorFlow implementation of Baidu's DeepSpeech architecture. Transcribe audio data, English model available. [Documentation](https://deepspeech.readthedocs.io/)

- [SpeechBrain](https://speechbrain.github.io/) - A PyTorch-based Speech Toolkit for speech/speaker recognition, speech enhancement, processing, and more. [GitHub repo](https://github.com/speechbrain/speechbrain)

- [Unmute (Kyutai)](https://kyutai.org/next/unmute) - [open source](https://kyutai.org/2025/07/03/tts-unmute-open-source.html) text-to-speech and speech-to-text model, [GitHub](https://github.com/kyutai-labs/delayed-streams-modeling).

- [vampnet](https://github.com/hugofloresgarcia/vampnet) - music generation with masked transformers. [arXiv paper](https://arxiv.org/abs/2307.04686), [supplementary page](https://hugo-does-things.notion.site/VampNet-Music-Generation-via-Masked-Acoustic-Token-Modeling-e37aabd0d5f1493aa42c5711d0764b33)

- [VibeVoice](https://microsoft.github.io/VibeVoice/) - VibeVoice is a novel framework designed for generating expressive, long-form, multi-speaker conversational audio, such as podcasts, from text.

- [voicebox](https://github.com/jamiepine/voicebox) - The open-source voice synthesis studio powered by Qwen3-TTS.

### Image, video, vision

- [PaperBanana](https://dwzhu-pku.github.io/PaperBanana/) - Automating Academic Illustration for AI Scientists. Visual language model trained on NeurIPS diagrams. [GitHub](https://github.com/dwzhu-pku/PaperBanana)

- [Krea](https://www.krea.ai/chat) - image and video generation from text prompt, enhancing image quality, image editing from text prompt.

- [Sora](https://openai.com/sora/) - OpenAI's text-to-video generation tool that allows users to create, animate, and remix videos from text prompts, images, and existing videos.

- [18 All-Time Classic Open Source Computer Vision Projects for Beginners](https://www.analyticsvidhya.com/blog/2020/09/18-open-source-computer-vision-projects-beginners/) by Analytics Vidhya

- [500-AI-Machine-learning-Deep-learning-Computer-vision-NLP-Projects-with-code](https://github.com/ashishpatel26/500-AI-Machine-learning-Deep-learning-Computer-vision-NLP-Projects-with-code) - links to many ML/DL projects and resources

- [Top 10 Computer Vision Papers 2020](https://github.com/louisfb01/Top-10-Computer-Vision-Papers-2020) - A list of the top 10 computer vision papers in 2020 with video demos, articles, code and paper reference.

- [awesome-ai-art-image-synthesis](https://github.com/altryne/awesome-ai-art-image-synthesis) - A list of awesome tools, ideas, prompt engineering tools, colabs, models, and helpers for the prompt designer playing with aiArt and image synthesis. Covers Dalle2, MidJourney, StableDiffusion, and open source tools.

- [Bringing-Old-Photos-Back-to-Life](https://github.com/microsoft/Bringing-Old-Photos-Back-to-Life) - Old Photo Restoration (Official PyTorch Implementation)

- [CLIP](https://github.com/openai/CLIP) - CLIP (Contrastive Language-Image Pretraining), Predict the most relevant text snippet given an image

- [CogView2](https://github.com/THUDM/CogView2) - official code repo for paper "CogView2: Faster and Better Text-to-Image Generation via Hierarchical Transformers" ([ArXiv](
https://doi.org/10.48550/arXiv.2204.14217)), [Example](https://github.com/THUDM/CogView2/files/8553662/big.1.pdf)

- [Cosmos](https://github.com/NVIDIA/Cosmos) - Cosmos is a world model development platform that consists of world foundation models, tokenizers and video processing pipeline to accelerate the development of Physical AI at Robotics & AV labs. Cosmos is purpose built for physical AI. The Cosmos repository will enable end users to run the Cosmos models, run inference scripts and generate videos. Docker options.

- [HunyuanVideo](https://github.com/Tencent/HunyuanVideo) - A Systematic Framework For Large Video Generation Model

- [DALL-E-2](https://openai.com/dall-e-2/) - a new AI system that can create realistic images and art from a description in natural language. [Tweet](https://twitter.com/_serajuddin/status/1520848051728007168?s=20&t=nslwWf9JTPC7QvRCnHNJQw). [How This A.I. Draws Anything You Describe](https://youtu.be/U1cF9QCu1rQ) 16m video by ColdFusion. [HOW DALL-E COULD POWER A CREATIVE REVOLUTION](https://www.theverge.com/23162454/openai-dall-e-image-generation-tool-creative-revolution), The Verge. [DALLE2-pytorch](https://github.com/lucidrains/DALLE2-pytorch) - Implementation of DALL-E 2, OpenAI's updated text-to-image synthesis neural network, in Pytorch. [min-dalle](https://github.com/kuprel/min-dalle) - min(DALL·E) is a fast, minimal port of DALL·E Mini to PyTorch

- [Deep-Live-Cam](https://github.com/hacksider/Deep-Live-Cam) - real time face swap and one-click video deepfake with only a single image. 

- [JoJoGAN](https://github.com/mchong6/JoJoGAN) - Official PyTorch repo for JoJoGAN: One Shot Face Stylization. [Arxiv](https://arxiv.org/abs/2112.11641)

- [Photo restoration with GFP-GAN](https://github.com/TencentARC/GFPGAN) - GFPGAN aims at developing Practical Algorithms for Real-world Face Restoration. [Online version](https://app.baseten.co/apps/QPp4nPE/operator_views/RqgOnqV)

- [Reve](https://app.reve.com/) - image editing model

- [seedream](https://seed.bytedance.com/en/seedream4_0) - advanced image generation/editing model 

- [Selfie2Anime](https://selfie2anime.com/) online tool and a [GitHub repo](https://github.com/t04glovern/selfie2anime)

- [stablediffusion](https://github.com/Stability-AI/stablediffusion) - High-Resolution Image Synthesis with Latent Diffusion Models

- [VGG](https://www.robots.ox.ac.uk/~vgg/) - Visual Geometry Group. Large source of image datasets. Also, practicals, demos, software, publications, more.

## DL Misc

- [100_days_of_CUDA](https://github.com/Firojpaudel/100_days_of_CUDA) - notes about learning CUDA

- [geospy.ai](https://geospy.ai/) - location identification from photos

- [app.wombo.art](https://app.wombo.art/) - deep generative model dreaming awesome images from text, Android and iOS apps available. [Tweet](https://twitter.com/iScienceLuvr/status/1468115406858514433?s=20) describing the VQGAN+CLIP technology behind it

- [CSrankings](https://github.com/emeryberger/CSrankings) - A web app for ranking computer science departments according to their research output in selective venues, and for finding active faculty across a wide range of areas. [Website](https://csrankings.org/#/index?all&us)

- [ColossalAI](https://github.com/hpcaitech/ColossalAI) - A Unified Deep Learning System for Big Model Era. Scaling deep learning models using data, pipeline, tensor, and sequence parallelism. 1D, 2D, 2.5D, 3D distributed operators. Examples of each. Written in PyTorch, needs a configuration file defining parallelism. Benchmarked against DeepSpeed, Megatron-LM. <details>
  <Summary>Paper</Summary>
  Li, Shenggui, Jiarui Fang, Zhengda Bian, Hongxin Liu, Yuliang Liu, Haichen Huang, Boxiang Wang, and Yang You. “Colossal-AI: A Uniﬁed Deep Learning System For Large-Scale Parallel Training,” n.d.
</details>

- [Elvis Saravia](https://github.com/omarsar) - machine learning researcher at Facebook AI, [Twitter account](https://twitter.com/omarsar0) to follow. His [starred repos](https://github.com/omarsar?tab=stars) are gold.

- [traingenerator.jrieke.com](https://traingenerator.jrieke.com) - A web app to generate template code for machine learning. [GitHub](https://github.com/jrieke/traingenerator), [Tweet](https://twitter.com/jrieke/status/1343587198671720449?s=20)

- [Deep-learning-in-cloud](https://github.com/zszazi/Deep-learning-in-cloud) - List of deep learning cloud providers

- [Deep learning resources](https://www.nature.com/articles/s41588-018-0295-5/tables/1) - (cloud) platforms, software, educational resources. From [Zou et al., “A Primer on Deep Learning in Genomics.”](https://www.nature.com/articles/s41588-018-0295-5)

- [Collections of GitHub repositories of deep learning projects, Analytics Vidhya](https://www.analyticsvidhya.com/blog/category/github/?utm_source=blog&utm_medium=6-open-source-data-science-projects-try-home)

- [Google Colab Free GPU Tutorial](https://medium.com/deep-learning-turkey/google-colab-free-gpu-tutorial-e113627b9f5d)

- [tpu-starter](https://github.com/ayaka14732/tpu-starter) - Everything you want to know about Google Cloud TPU

- [How to use R with Google Colaboratory?](https://stackoverflow.com/questions/54595285/how-to-use-r-with-google-colaboratory), direct link to [a new R-notebook](https://colab.research.google.com/notebook#create=true&language=r)

- [Deep-Reinforcement-Learning-Algorithms-with-PyTorch](https://github.com/p-christ/Deep-Reinforcement-Learning-Algorithms-with-PyTorch) - PyTorch implementations of deep reinforcement learning algorithms and environments

- [ML Visuals](https://github.com/dair-ai/ml-visuals) - Visuals contains figures and templates which you can reuse and customize to improve your scientific writing. [Google Slides](https://docs.google.com/presentation/d/11mR1nkIR9fbHegFkcFq8z9oDQ5sjv8E3JJp1LfLGKuk/edit#slide=id.g78327f1586_1537_920)

- [Machine-Learning-Figures](https://github.com/Neuraxio/Machine-Learning-Figures) - images of most representative concepts and diagrams for machine- and deep learning.

- [TorchDR](https://github.com/TorchDR/TorchDR) - PyTorch Dimensionality Reduction

# Awesome Machine learning

- [awesome-machine-learning](https://github.com/josephmisiti/awesome-machine-learning) - A curated list of awesome Machine Learning frameworks, libraries and software

- [awesome-machine-learning-interpretability](https://github.com/jphall663/awesome-machine-learning-interpretability) - A curated list of awesome machine learning interpretability resources

- [awesome-machine-learning-operations](https://github.com/EthicalML/awesome-machine-learning-operations) - A curated list of awesome open source libraries to deploy, monitor, version and scale your machine learning

- [awesome-courses](https://github.com/prakhar1989/awesome-courses) - List of awesome university courses for learning Computer Science

- [Best-of Machine Learning with Python](https://github.com/ml-tooling/best-of-ml-python) - A ranked list of awesome machine learning Python libraries. Updated weekly.

- [data-science](https://github.com/open-source-society/data-science) - "Path to a free self-taught education in Data Science!" - Open Source Society University, a collection of free online courses in logical order of learning data science. Massive list of courses, from linear algebra and calculus to R/Python programming/machine learning

- [Data-science-best-resources](https://github.com/tirthajyoti/Data-science-best-resources) - Carefully curated resource links for data science in one place

- [free-data-science](https://github.com/alastairrushworth/free-data-science) - Thematic list of high-quality data science resources. R, Python, Shell, Regular Expressions, Git, Docker, Markdown/Latex, Statistics, Machine/Deep learning, Visualization, Time Series, Spatial Analysis, more.

- [machine_learning](https://github.com/davetang/machine_learning) - Machine learning in R notes by Dave Tang

- [machine-learning-interview](https://github.com/khangich/machine-learning-interview) - Machine Learning Interviews from FAANG, Snapchat, LinkedIn. More info at [mlengineer.io](https://mlengineer.io/)

- [machine-learning-notes](https://github.com/rasbt/machine-learning-notes) - Collection of useful machine learning codes and snippets, Jupyter notebooks, by [Sebastian Raschka](https://github.com/rasbt). 


## ML Books

- [AI-pdf-books](https://github.com/MinhNguyenDS/AI-pdf-books) - The AI/Data book repository for AI Engineers, ML Engineers, LLMOps, MLOps, and Data Scientists

- [Probabilistic Machine Learning: An Introduction](https://probml.github.io/pml-book/book1.html) by [Kevin Patrick Murphy](https://www.cs.ubc.ca/~murphyk/), 2022 edition. Intro (probability, statistics, decision theory, information theory, linear algebra), linear models, nonparametric modeling, deep neural networks, dimensionality reduction, clustering, more. [GitHub](https://github.com/probml/pml-book), [Tweet1](https://twitter.com/omarsar0/status/1345021214671122433?s=20), [Tweet2](https://twitter.com/omarsar0/status/1494692845634174980?s=20&t=7IYo6CcxpTRrdh487t0_mw)

- [Mathematics for Machine Learning](https://mml-book.github.io), 2020 by Marc Peter Deisenroth, A. Aldo Faisal, and Cheng Soon Ong. 

- [Linear_Algebra_With_Python](https://github.com/MacroAnalyst/Linear_Algebra_With_Python) - Lecture Notes for Linear Algebra Featuring Python. These lecture notes are intended for introductory linear algebra courses, suitable for university students, programmers, data analysts, algorithmic traders and etc.

- [Mathematics for Machine Learning](https://gwthomas.github.io/docs/math4ml.pdf) by Garrett Thomas. [Tweet](https://twitter.com/svpino/status/1346442575557758976?s=20)

- [A Machine Learning Primer](https://www.confetti.ai/assets/ml-primer/ml_primer.pdf) by Mihail Eric @mihail_eric. [Tweet](https://twitter.com/omarsar0/status/1312697532414394370?s=20)

- [100+ Free Data Science Books](http://www.learndatasci.com/free-books/)

- [ciml](https://github.com/hal3/ciml) - book "A Course in Machine Learning". [Online version](http://ciml.info/)

- [Interpretable Machine Learning](https://christophm.github.io/interpretable-ml-book/) book by Christoph Molnar, A Guide for Making Black Box Models Explainable. [LearnPub](https://leanpub.com/interpretable-machine-learning)

- [Introduction to Machine Learning](http://robotics.stanford.edu/people/nilsson/mlbook.html) book by Nils Nilsson, free PDF

- [hands-on-machine-learning-with-r](https://github.com/koalaverse/hands-on-machine-learning-with-r) - Hands-on Machine Learning with R: An applied book covering the fundamentals of machine learning with R. [Supplementary material](https://github.com/koalaverse/homlr), [Online version](https://bradleyboehmke.github.io/HOML/)

- [mit-deep-learning-book-pdf](https://github.com/janishar/mit-deep-learning-book-pdf) - MIT Deep Learning Book, PDF of the original http://www.deeplearningbook.org/ book. 

- [ML_for_Hackers](https://github.com/johnmyleswhite/ML_for_Hackers) - Code accompanying the book "[Machine Learning for Hackers](http://shop.oreilly.com/product/0636920018483.do)"

- [rtemis](https://github.com/egenn/rtemis) - Advanced Machine Learning and Visualization in R. [Book](https://rtemis.netlify.com/)

- [Feature Engineering and Selection: A Practical Approach for Predictive Models](https://bookdown.org/max/FES/) by Kuhn and Johnson, [GitHub](https://github.com/topepo/FES)



## ML Courses & Tutorials

- [Harvard CS50 (2023)](https://youtu.be/LfaMVlDaQ24?feature=shared) – Full Computer Science University Course. An introduction to the intellectual enterprises of computer science and the art of programming. 26h video.

- [Machine Learning 2021](https://bioinformaticsdotca.github.io/MLE_2021) - a seven-module course covering basics of machine learning, by Bioinformatics.ca. [Youtube playlist](https://www.youtube.com/playlist?list=PL3izGL6oi0S_zXasgxccctQLNhIyVT_5o), [Course material on Google Drive](https://drive.google.com/drive/folders/1YBI_ellYJ7AKl2O1Y1glIqFxALjG2WPh)

- [Full Stack Deep Learning](https://course.fullstackdeeplearning.com) - from development to deployment of machine learning methods

- [40+ Modern Tutorials Covering All Aspects of Machine Learning](https://www.datasciencecentral.com/profiles/blogs/40-tutorials-covering-all-aspects-of-machine-learning), [Tweet](https://twitter.com/KirkDBorne/status/1183944499711631361?s=20)

- [100-Days-Of-ML-Code](https://github.com/Avik-Jain/100-Days-Of-ML-Code) - 100 Days of Machine Learning Coding as proposed by Siraj Raval. Illustrated step-by-step guides with code and data. Links to videos.

- [Code for Workshop: Introduction to Machine Learning with R](https://shirinsplayground.netlify.com/2018/06/intro_to_ml_workshop_heidelberg/) by Shirin Glander. [More in her blog posts, twitter etc.](https://shirinsplayground.netlify.com/)

- [aml-london-2019](https://github.com/topepo/aml-london-2019) - Course materials for Applied Machine Learning course in 2019 in London, by Max Kuhn

- [aml-training](https://github.com/tidymodels/aml-training) - The most recent version of the Applied Machine Learning notes, related to the [parsnip R package](https://github.com/tidymodels/parsnip) by Max Kuhn

- [cs-video-courses](https://github.com/Developer-Y/cs-video-courses) - List of 800+ Computer Science courses with video lectures, [Tweet](https://twitter.com/PrasoonPratham/status/1367404646101184518?s=20)

- [Data-Analysis-and-Machine-Learning-Projects](https://github.com/rhiever/Data-Analysis-and-Machine-Learning-Projects) - Randy Olson's data analysis and machine learning projects

- [google-interview-university]((https://github.com/jwasham/google-interview-university)) - List of ML/CS courses. A complete daily plan for studying to become a Google software engineer

- [H2O-3](https://github.com/h2oai/h2o-3) - The third version of H2OAI - Open Source Fast Scalable Machine Learning Platform For Smarter Applications: Deep Learning, Gradient Boosting & XGBoost, Random Forest, Generalized Linear Modeling (Logistic Regression, Elastic Net), K-Means, PCA, Stacked Ensembles, Automatic Machine Learning (AutoML), etc.

- [machine-learning-for-software-engineers](https://github.com/ZuzooVn/machine-learning-for-software-engineers) - A complete daily plan for studying to become a machine learning engineer

- [Machine-Learning-in-R](https://github.com/dlab-berkeley/Machine-Learning-in-R) - Workshop (6 hours): preprocessing, cross-validation, lasso, decision trees, random forest, xgboost, superlearner ensembles

- [LatinR-2019-h2o-tutorial](https://github.com/ledell/LatinR-2019-h2o-tutorial) - H2O Machine Learning Tutorial in R

- [lecture_i2ml](https://github.com/compstat-lmu/lecture_i2ml) - Introduction to Machine Learning (regression/classification, performance evaluation, parameter tuning, random forests), Python

- [mlcourse.ai](https://github.com/Yorko/mlcourse.ai) - Open Machine Learning course mlcourse.ai, 2018 English version. [Online version](https://mlcourse.ai), [Video](https://www.youtube.com/watch?v=QKTuw4PNOsU&list=PLVlY_7IJCMJeRfZ68eVfEcu-UcN9BbwiX)

- [MLfromscratch](https://github.com/patrickloeber/MLfromscratch) - Machine Learning algorithm implementations from scratch. [Youtube videos](https://www.youtube.com/playlist?list=PLqnslRFeH2Upcrywf-u2etjdxxkL8nl7E)

- [MTH594_MachineLearning](https://github.com/diefimov/MTH594_MachineLearning) - The materials for the course MTH 594 Advanced data mining: theory and applications (Dmitry Efimov, American University of Sharjah)

- [pattern_classification](https://github.com/rasbt/pattern_classification) - A collection of tutorials and examples for solving and understanding machine learning and pattern classification tasks

- [sklearn-classification](https://github.com/dformoso/sklearn-classification) - Data Science Notebook on a Classification Task, using sklearn and Tensorflow. Jupyter Notebook, the Census Income Dataset to predict whether an individual's income exceeds $50K/yr based on census data. Docker-wrapped

- [supervised-ML-case-studies-course](https://github.com/juliasilge/supervised-ML-case-studies-course) - Supervised machine learning case studies in R. [Book](https://supervised-ml-course.netlify.com/)

- [useR-machine-learning-tutorial](https://github.com/ledell/useR-machine-learning-tutorial) - useR! 2016 Tutorial: Machine Learning Algorithmic Deep Dive. IPython notebooks running R kernel


## ML Videos

- [Probabilistic Machine Learning — Philipp Hennig, 2021](https://www.youtube.com/playlist?list=PL05umP7R6ij1tHaOFY96m5uX3J21a6yNd), [Tweet](https://twitter.com/omarsar0/status/1383360564710174720?s=20)

- [10 Powerful YouTube Channels for Data Science Aspirants](https://www.analyticsvidhya.com/blog/2020/08/10-powerful-youtube-channels-for-data-science-aspirants/) - Analytics Vidhya's post. [Sentdex](https://www.youtube.com/c/sentdex/playlists), [3Blue1Brown](https://www.youtube.com/c/3blue1brown/playlists), [freeCodeCamp.org](https://www.youtube.com/c/Freecodecamp/playlists), [StatQuest](https://www.youtube.com/c/joshstarmer/playlists), [Krish Naik](https://www.youtube.com/user/krishnaik06/playlists), [Python Programmer](https://www.youtube.com/c/FlickThrough/playlists), [Corey Schafer](https://www.youtube.com/c/Coreyms/playlists), [Tech With Tim](https://www.youtube.com/c/TechWithTim/playlists), [Brandon Foltz](https://www.youtube.com/c/BrandonFoltz/playlists), [365 Data Science](https://www.youtube.com/c/365DataScience/playlists)

- NC ASA Webinar: Introduction to Machine Learning, by Dr. Funda Gunes, [Part 1](https://www.youtube.com/watch?v=UcV17JEs5eQ), [Part 2](https://www.youtube.com/watch?v=fv-l4AuAgns). A one hour overview of the main machine learning concepts

- [Learning from data](https://work.caltech.edu/lectures.html#lectures) - Statistical learning theory course from Caltech, taught by Feynman Prize winner Professor Yaser Abu-Mostafa. Videos, slides

- [Machine Learning for Everybody – Full Course](https://youtu.be/i_LwzRVP7bg) - 3h 53m video, from intro, kNN, Naive Bayes, regression, SVM to TensorFlow

- [Statistical Machine Learning: Spring 2017](http://www.stat.cmu.edu/~ryantibs/statml/) by Ryan Tibshirani, Larry Wasserman, Carnegie Mellon University.

## ML Papers

- Whalen, Sean, Jacob Schreiber, William S. Noble, and Katherine S. Pollard. “Navigating the Pitfalls of Applying Machine Learning in Genomics.” Nature Reviews Genetics 23, no. 3 (March 2022): 169–81. https://doi.org/10.1038/s41576-021-00434-9. - Five machine learning problems in genomics, distributional differences, dependency structure, confounding variables, information leakage, unbalanced data. Description, examples, solutions.

- Domingos, Pedro. “A Few Useful Things to Know about Machine Learning.” Communications of the ACM 55, no. 10 (October 1, 2012): 78. https://doi.org/10.1145/2347736.2347755. Twelve lessons for machine learning. Overview of machine learning problems and algorithms, problem of overfitting, causes and solutions, curse of dimensionality, issues with high-dimensional data, feature engineering, bagging, boosting, stacking, model sparsity. [Video lectures](https://www.youtube.com/user/UWCSE/playlists?shelf_id=16&sort=dd&view=50)

## ML Tools

- [mlr3](https://mlr3.mlr-org.com/) - Machine learning in R R package, the unified interface to classification, regression, survival analysis, and other machine learning tasks. [GitHub repo](https://github.com/mlr-org/mlr3), [mlr3gallery](https://mlr3gallery.mlr-org.com/) - Examples of problems and code solutions, [mlr3 Manual](https://mlr3book.mlr-org.com/) - mlr3 bookdown. More on the [mlr3 package site](https://github.com/mlr-org/mlr3), including videos

## ML Misc

- [The Algorithms - R](https://github.com/TheAlgorithms/R) - GitHub repo with code examples of main machine learning algorithms

- [algorithms_in_ipython_notebooks](https://github.com/rasbt/algorithms_in_ipython_notebooks) - A repository with IPython notebooks of algorithms implemented in Python. [https://github.com/rasbt/algorithms_in_ipython_notebooks]

- [awesome-decision-tree-papers](https://github.com/benedekrozemberczki/awesome-decision-tree-papers) - A collection of research papers on decision, classification and regression trees with implementations

- [Understanding the Bias-Variance Tradeoff](http://scott.fortmann-roe.com/docs/BiasVariance.html) - bias, variance, total error, classic figures and explanation by Scott Fortmann-Roe.

- [lares](https://github.com/laresbernardo/lares) - R Library for Analytics and Machine Learning

- [ml_techniques](https://github.com/ShirinG/ml_techniques) - R code for performing typical ML tasks and techniques, e.g., naive Bayes, random forest, by Shirin Glander

- [ML-From-Scratch](https://github.com/eriklindernoren/ML-From-Scratch) - Bare bones Python implementations of some of the fundamental Machine Learning models and algorithms

- [Gradient Boosting Essentials in R Using XGBOOST](http://www.sthda.com/english/articles/35-statistical-machine-learning-essentials/139-gradient-boosting-essentials-in-r-using-xgboost/)

- [MLPB](https://github.com/ben519/MLPB) - Machine Learning Problem Bible, problems and solutions in R. XGBoost, SVM, neural networks, and other methods

- [resources_2025](https://github.com/PatWalters/resources_2025) - Machine Learning in Drug Discovery Resources 2024

- Best XGBoost settings: "a second xgboost version (xgboost_best) with the best parameter settings that I obtained in on of my [publications](https://arxiv.org/abs/1802.09596). These are: nrounds=500, eta=0.0518715, subsample=0.8734055, booster=”gbtree”, max_depth=11, min_child_weight=1.750185, colsample_bytree=0.7126651, colsample_bylevel=0.6375492." From [Is catboost the best gradient boosting R package?](https://www.r-bloggers.com/is-catboost-the-best-gradient-boosting-r-package/) post on r-bloggers.com

# Material in Chinese

- [Autopilot-Notes](https://github.com/gotonote/Autopilot-Notes) - Autonomous driving notes summarizing the basics, hardware, perception, position, planning, control, product, tools, and manufacturing plan topics.

# Material in Russian

- [GigaChat](https://giga.chat/) - Russian language-focused language model. Based on the mixture of experts (MoE) architecture, GPT-3, 13B parameters. 2 min [Video](https://youtu.be/TDD9av314XY?feature=shared) demo. [Leaderboard](https://mera.a-ai.ru/ru/submits/11273). Alternatives: [YandexGPT5](https://ya.ru/ai/gpt), [Cotype](https://mts.ai/product/cotype/). [GigaAM](https://github.com/salute-developers/GigaAM) for speech processing. Models on [Huggingface](https://huggingface.co/ai-sage/models). @gigachat_bot Telegram bot. <details>
  <summary>Paper</summary>
  team, GigaChat, Mamedov Valentin, Evgenii Kosarev, Gregory Leleytner, Ilya Shchuckin, Valeriy Berezovskiy, Daniil Smirnov, et al. “GigaChat Family: Efficient Russian Language Modeling Through Mixture of Experts Architecture.” arXiv, June 11, 2025. https://doi.org/10.48550/arXiv.2506.09440.
</details>

- [Scientific_graphics_in_python](https://github.com/whitehorn/Scientific_graphics_in_python) - matplotlib for scientific graphics. 3 parts, 13 chapters. By Pavel Shabanov

- [ml-course-hse](https://github.com/esokolov/ml-course-hse) - machine learning course at the Computer Sciences Department, High Schoool of Economy. Multiple years, videos

- [mlcourse_open](https://github.com/Yorko/mlcourse_open) - OpenDataScience Machine Learning course (Both in English and Russian). Python-based ML course, with video lectures. [Video](https://www.youtube.com/playlist?list=PLVlY_7IJCMJdgcCtQfzj5j8OVB_Y0GJCl)

- [DL_CSHSE_spring2018](https://github.com/aosokin/DL_CSHSE_spring2018) - Deep learning, Anton Osokin, Higher School of Economics, Computer Sciences Department (Russian), course material, and [video lectures](https://www.youtube.com/playlist?list=PLzY5g-rVmFayEkCcgO3_-it6HZwPZL3ld)

- [Ordinary Differential Equations](https://ode.mathbook.info/) - Обыкновенные дифференциальные уравнения, Интерактивный учебник, Илья Щуров (НИУ ВШЭ)

- [Calculus](https://calculus.mathbook.info) - Математический анализ, Записки лекций, Илья Щуров (НИУ ВШЭ). [Tweet](https://twitter.com/ilyaschurov/status/1432811362904944644?s=20)

- [mathprofi.ru](http://mathprofi.ru) - Высшая математика – просто и доступно. [Mirror](http://mathprofi.net)
