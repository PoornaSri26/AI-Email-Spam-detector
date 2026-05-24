$(document).ready(function() {
    // Character counter
    $('#message').on('input', function() {
        let len = $(this).val().length;
        $('#charCount').text(len + ' characters');
    });

    // Example buttons
    $('#exampleHam').click(function() {
        $('#message').val("Hi John, let's meet at 6pm for dinner. See you then!");
        $('#charCount').text($('#message').val().length + ' characters');
    });
    $('#exampleSpam').click(function() {
        $('#message').val("FREE CASH!!! Claim your $1000 prize now!!! Only today! Click http://bit.ly/fake");
        $('#charCount').text($('#message').val().length + ' characters');
    });

    // Form submission
    $('#spamForm').submit(function(e) {
        e.preventDefault();
        let msg = $('#message').val().trim();
        if (msg === "") {
            alert("Please enter a message.");
            return;
        }

        $('#submitBtn').prop('disabled', true).text('Analysing...');
        $('#resultCard').addClass('d-none');

        $.ajax({
            url: '/predict',
            type: 'POST',
            contentType: 'application/json',
            data: JSON.stringify({ message: msg }),
            success: function(data) {
                let prediction = data.prediction;
                let confidence = data.confidence;
                let isSpam = (prediction === 'Spam');
                
                $('#predictionText').html(isSpam ? 
                    '<span class="text-danger">🚨 SPAM DETECTED</span>' : 
                    '<span class="text-success">✅ NOT SPAM</span>');
                
                let bar = $('#confidenceBar');
                bar.css('width', confidence + '%');
                bar.text(confidence + '%');
                bar.attr('class', 'progress-bar progress-bar-striped ' + (isSpam ? 'bg-danger' : 'bg-success'));
                
                if (data.spam_words && data.spam_words.length > 0) {
                    $('#spamWords').html('<strong>Top spam indicators:</strong> ' + data.spam_words.join(', '));
                } else {
                    $('#spamWords').html('');
                }
                
                $('#resultCard').removeClass('d-none');
            },
            error: function() {
                alert('Error processing request');
            },
            complete: function() {
                $('#submitBtn').prop('disabled', false).text('🔍 Detect Spam');
            }
        });
    });
});
