// KrishiAI CI/CD pipeline
// git push → GitHub webhook → Jenkins:
//   build test image → MLOps model gate → tests → build image → push to Docker Hub
//   → Ansible deploys to Kubernetes (rolling update, auto-rollback) → logs flow to ELK
pipeline {
    agent any

    triggers {
        githubPush()               // "GitHub hook trigger for GITScm polling"
        pollSCM('H/5 * * * *')     // fallback if the webhook tunnel is down
    }

    options {
        timestamps()
        disableConcurrentBuilds()
        buildDiscarder(logRotator(numToKeepStr: '15'))
        timeout(time: 45, unit: 'MINUTES')
    }

    environment {
        DOCKERHUB_USER = 'sasank2305'
        IMAGE          = "${DOCKERHUB_USER}/krishiai"
        TAG            = "${BUILD_NUMBER}"
        ANSIBLE_VENV   = "${HOME}/.cache/krishiai/ansible-venv"
    }

    stages {
        stage('Checkout') {
            steps {
                checkout scm
                sh 'git log -1 --oneline'
            }
        }

        stage('Build test image') {
            steps {
                sh 'docker build --target test -t krishiai-test:$TAG .'
            }
        }

        stage('Model validation (MLOps gate)') {
            steps {
                sh '''
                    mkdir -p reports
                    docker run --rm -v "$WORKSPACE/reports:/app/reports" krishiai-test:$TAG \
                        python scripts/validate_model.py --report reports/model_report.json
                '''
            }
        }

        stage('Unit & API tests') {
            steps {
                sh 'docker run --rm -v "$WORKSPACE/reports:/app/reports" krishiai-test:$TAG pytest --junitxml=reports/junit.xml'
            }
            post {
                always { junit 'reports/junit.xml' }
            }
        }

        stage('Build image') {
            steps {
                sh '''
                    docker build --target runtime \
                        --build-arg APP_VERSION=$TAG \
                        --build-arg GIT_COMMIT=$GIT_COMMIT \
                        -t $IMAGE:$TAG -t $IMAGE:latest .
                '''
            }
        }

        stage('Push to Docker Hub') {
            steps {
                withCredentials([usernamePassword(credentialsId: 'dockerhub-creds',
                        usernameVariable: 'DH_USER', passwordVariable: 'DH_PASS')]) {
                    sh '''
                        echo "$DH_PASS" | docker login -u "$DH_USER" --password-stdin
                        docker push $IMAGE:$TAG
                        docker push $IMAGE:latest
                    '''
                }
            }
        }

        stage('Deploy to Kubernetes (Ansible)') {
            steps {
                // The Ansible Vault password lives in Jenkins credentials, never in git.
                withCredentials([file(credentialsId: 'krishiai-vault-pass', variable: 'VAULT_PASS_FILE')]) {
                    sh '''
                        if [ ! -x "$ANSIBLE_VENV/bin/ansible-playbook" ]; then
                            python3 -m venv "$ANSIBLE_VENV"
                            "$ANSIBLE_VENV/bin/pip" install -q -r ansible/requirements.txt
                        fi
                        "$ANSIBLE_VENV/bin/ansible-galaxy" collection install -r ansible/requirements.yml > /dev/null
                        cd ansible
                        "$ANSIBLE_VENV/bin/ansible-playbook" deploy.yml \
                            -e image_tag=$TAG \
                            --vault-password-file "$VAULT_PASS_FILE"
                    '''
                }
            }
        }
    }

    post {
        always {
            archiveArtifacts artifacts: 'reports/*', allowEmptyArchive: true
            sh 'docker logout || true'
            sh 'docker image rm krishiai-test:$TAG || true'
        }
        success {
            echo "KrishiAI build ${TAG} is live at http://localhost:30080 — logs in Kibana at http://localhost:5601"
        }
        failure {
            echo 'Pipeline failed. If the deploy stage failed, Ansible already rolled Kubernetes back to the previous build.'
        }
    }
}
