{# Sphinx's default template, with the title in monospace. #}
{{ ("``" ~ fullname ~ "``") | underline }}

.. currentmodule:: {{ module }}

.. auto{{ objtype }}:: {{ objname }}

{% if objtype == "function" %}
.. minigallery:: {{ fullname }}
   :add-heading: Gallery examples
{% endif %}
