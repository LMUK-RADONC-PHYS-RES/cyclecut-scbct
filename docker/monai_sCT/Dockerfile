FROM projectmonai/monai:latest
LABEL authors="ndelopoulos"

# Copy the requirements.txt file to the container
COPY requirements.txt .

# Install system package dependencies
RUN apt update
RUN apt install -y graphviz openssh-client

# Install any additional dependencies
RUN pip install --no-cache-dir -r requirements.txt
# Install nnUNet
RUN --mount=type=ssh \
    mkdir -p -m 0700 ~/.ssh && \
    ssh-keyscan gitlab.lrz.de >> ~/.ssh/known_hosts && \
    git clone git@gitlab.lrz.de:lmuk-radonc-phys-res/athummerer/nnunet.git
RUN cd nnunet && pip install -e .
ENV nnUNet_raw="/data_full/nnUNet_raw"
ENV nnUNet_preprocessed="/data_full/nnUNet_preprocessed"
ENV nnUNet_results="/data_full/nnUNet_results"

RUN pip install numpy==1.26.4
RUN pip uninstall torch torchvision -y
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cu129


# Reduce white space on the sides of jupyter
RUN mkdir -p ~/.jupyter/custom/
RUN echo ".container { width:95% !important; }" > ~/.jupyter/custom/custom.css
