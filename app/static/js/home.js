// Cyberpunk Home UI Enhancements
// Dark mode toggle, animations, interactions

// Dark mode toggle
document.addEventListener('DOMContentLoaded', function() {
    const toggle = document.getElementById('dark-mode-toggle');
    const body = document.body;
    
    // Load saved theme
    if (localStorage.getItem('darkMode') === 'enabled') {
        body.classList.add('dark-mode');
        toggle.checked = true;
    }
    
    toggle.addEventListener('change', function() {
        if (this.checked) {
            body.classList.add('dark-mode');
            localStorage.setItem('darkMode', 'enabled');
        } else {
            body.classList.remove('dark-mode');
            localStorage.setItem('darkMode', 'disabled');
        }
    });
    
    // Smooth scroll for nav links
    document.querySelectorAll('a[href^=\"#\"]').forEach(anchor => {
        anchor.addEventListener('click', function (e) {
            e.preventDefault();
            document.querySelector(this.getAttribute('href')).scrollIntoView({
                behavior: 'smooth'
            });
        });
    });
    
// Smooth scroll for nav links
    document.querySelectorAll('a[href^=\"#\"]').forEach(anchor => {
        anchor.addEventListener('click', function (e) {
            e.preventDefault();
            const target = document.querySelector(this.getAttribute('href'));
            if (target) {
                target.scrollIntoView({
                    behavior: 'smooth'
                });
            }
        });
    });

    // Animate stats/sections on scroll
    const observer = new IntersectionObserver((entries) => {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                entry.target.classList.add('animate');
            }
        });
    }, { threshold: 0.1 });
    
    // Observe animated elements
    document.querySelectorAll('.animate-on-scroll').forEach(el => {
        observer.observe(el);
    });
    
    // Sticky header scroll effect
    window.addEventListener('scroll', () => {
        const header = document.querySelector('.sticky-header');
        if (header) {
            if (window.scrollY > 100) {
                header.classList.add('scrolled');
            } else {
                header.classList.remove('scrolled');
            }
        }
    });
    
    // Graph hover
    const graph = document.querySelector('.comparison-graph');
    if (graph) {
        graph.addEventListener('mouseenter', () => {
            graph.style.transform = 'scale(1.02)';
        });
        graph.addEventListener('mouseleave', () => {
            graph.style.transform = 'scale(1)';
        });
    }
    
    // Neon glow pulse for CTA
    const cta = document.querySelector('.get-started .btn-primary');
    if (cta) {
        setInterval(() => {
            cta.style.boxShadow = '0 0 20px #00ff88, 0 0 40px #00ff88';
        }, 2000);
        setInterval(() => {
            cta.style.boxShadow = '0 5px 20px rgba(0,255,136,0.4)';
        }, 2200);
    }
    
    // Graph hover zoom
    const graph = document.querySelector('.comparison-graph');
    if (graph) {
        graph.addEventListener('mouseenter', () => {
            graph.style.transform = 'scale(1.05)';
            graph.style.transition = 'transform 0.3s ease';
        });
        graph.addEventListener('mouseleave', () => {
            graph.style.transform = 'scale(1)';
        });
    }
});

