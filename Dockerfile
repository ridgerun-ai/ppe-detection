# -------- Stage 1: Build FFmpeg --------
FROM ubuntu:22.04 AS ffmpeg-builder

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update -qq && apt-get install -y \
    autoconf \
    automake \
    build-essential \
    cmake \
    git \
    libass-dev \
    libfreetype6-dev \
    libgnutls28-dev \
    libmp3lame-dev \
    libsdl2-dev \
    libtool \
    libva-dev \
    libvdpau-dev \
    libvorbis-dev \
    libxcb1-dev \
    libxcb-shm0-dev \
    libxcb-xfixes0-dev \
    meson \
    ninja-build \
    pkg-config \
    texinfo \
    wget \
    yasm \
    nasm \
    libx264-dev \
    zlib1g-dev

WORKDIR /ffmpeg_sources
RUN wget -O ffmpeg-snapshot.tar.bz2 https://ffmpeg.org/releases/ffmpeg-snapshot.tar.bz2 \
    && tar xjvf ffmpeg-snapshot.tar.bz2

WORKDIR /ffmpeg_sources/ffmpeg
RUN ./configure \
  --prefix="/ffmpeg_build" \
  --pkg-config-flags="--static" \
  --extra-cflags="-I/ffmpeg_build/include" \
  --extra-ldflags="-L/ffmpeg_build/lib" \
  --extra-libs="-lpthread -lm" \
  --ld="g++" \
  --bindir="/ffmpeg_bin" \
  --enable-gpl \
  --enable-libx264 \
  --enable-nonfree

RUN make -j$(nproc) && make install

# -------- Stage 2: Main Image --------
FROM ubuntu:22.04

ARG VOYAGER_SDK_VER
ENV DEBIAN_FRONTEND=noninteractive

# Install dependencies
RUN apt-get update && \
    apt-get install -y \
    curl \
    git \
    lsb-release \
    pciutils \
    sudo \
    && update-pciids \
    && rm -rf /var/lib/apt/lists/*

# Clone the Voyager SDK
RUN git clone --depth 1 -b ${VOYAGER_SDK_VER} \
    https://github.com/axelera-ai-hub/voyager-sdk.git

# Install Voyager SDK
WORKDIR /voyager-sdk
RUN --mount=type=secret,id=axelera_token,env=AXELERA_TOKEN \
    --mount=type=secret,id=axelera_email,env=AXELERA_EMAIL \
    ./install.sh --YES --no-driver --user ${AXELERA_EMAIL} --token ${AXELERA_TOKEN}

ENV VIRTUAL_ENV=/voyager-sdk/venv
ENV PATH="$VIRTUAL_ENV/bin:$PATH"

# Download yolov8n-ppe
RUN pip install gdown \
    && gdown 1XfdJ3ftchO6jNHrmohoFILuM-exM0HeJ -O yolov8n-ppe.zip \
    && unzip yolov8n-ppe.zip \
    && rm yolov8n-ppe.zip

# Copy ffmpeg from builder stage
COPY --from=ffmpeg-builder /ffmpeg_bin /usr/local/bin

# Install ppe-detection
WORKDIR /ppe-detection
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . /ppe-detection
RUN pip install .

WORKDIR /voyager-sdk
CMD ["bash", "-c", "source venv/bin/activate && cd /ppe-detection && exec ppe-detection"]
