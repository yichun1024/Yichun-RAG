FROM docker.elastic.co/elasticsearch/elasticsearch:8.15.0

ARG IK_VERSION=8.15.0
RUN bin/elasticsearch-plugin install --batch \
    https://get.infini.cloud/elasticsearch/analysis-ik/${IK_VERSION}
