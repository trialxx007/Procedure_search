IMAGE_NAME     := assistant-procedures
CONTAINER_NAME := assistant-procedures
PORT           := 8501
ENV_FILE       := .env
ENV_DOCKER     := .env.docker

.PHONY: build run stop logs shell clean quick

# Raccourci pour tout relancer proprement d'un coup
quick: stop build run

build:
	docker build --no-cache -t $(IMAGE_NAME) .

$(ENV_DOCKER): $(ENV_FILE)
	@cp $< $@
	@sed -i 's/ = /=/g' $@
	@sed -i 's/"//g' $@
	@echo "STREAMLIT_SERVER_ADDRESS=0.0.0.0" >> $@
	@echo "STREAMLIT_SERVER_PORT=$(PORT)" >> $@
	@echo "TESSERACT_CMD=/usr/bin/tesseract" >> $@
	@echo "POPPLER_BIN=/usr/bin" >> $@

run: $(ENV_DOCKER)
	-docker rm -f $(CONTAINER_NAME) 2>/dev/null || true
	docker run -d \
		-p $(PORT):$(PORT) \
		--env-file $(ENV_DOCKER) \
		--memory="4g" \
		-v ".:/app" \
		-v "hf_cache:/root/.cache/huggingface" \
		-v "torch_cache:/root/.cache/torch" \
		--name $(CONTAINER_NAME) \
		$(IMAGE_NAME)
	@echo "⏳ Démarrage (téléchargement modèle ~3min la première fois)..."
	@sleep 3
	@docker logs --tail 5 $(CONTAINER_NAME)
	@echo ""
	@echo "✅ http://localhost:$(PORT)"

stop:
	-docker stop $(CONTAINER_NAME) 2>/dev/null || true
	-docker rm $(CONTAINER_NAME) 2>/dev/null || true

logs:
	docker logs -f $(CONTAINER_NAME)

shell:
	docker exec -it $(CONTAINER_NAME) /bin/sh

clean: stop
	-docker rmi $(IMAGE_NAME) 2>/dev/null || true
	-docker volume rm hf_cache torch_cache 2>/dev/null || true
	-rm -f $(ENV_DOCKER)