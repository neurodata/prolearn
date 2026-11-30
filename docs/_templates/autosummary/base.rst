{# Sphinx's default template, with the title in monospace. #}
{{ ("``" ~ fullname ~ "``") | underline }}

.. currentmodule:: {{ module }}

.. auto{{ objtype }}:: {{ objname }}
