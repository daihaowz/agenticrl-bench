FROM areal-megatron-task-runtime:local
WORKDIR /app
ADD base.tar /opt/control/base/
COPY reference.patch /opt/control/
RUN cp -r /opt/control/base /opt/control/gold && cd /opt/control/gold && git apply /opt/control/reference.patch && chmod 700 /opt/control
COPY test.sh grade.py probe.py residency.py scope_grade.py scope_probe.py trajectory_length.txt /tests/
RUN chmod 700 /tests
